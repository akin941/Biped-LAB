//! `biped-runtime`: runs the control loop against the MuJoCo sim bridge.
//!
//! ```text
//! biped-runtime (--connect 127.0.0.1:PORT
//!                | (--device DEV | --hw-sim) --hello FILE [--servos sts|pwm]
//!                  [--map FILE (sts)] --imu upright|mpu6050:I2C_DEV[:MOUNT]|mpu6050:sim
//!                  [--tof vl53l0x:I2C_DEV:GPIOCHIP:PIN,PIN,PIN|vl53l0x:sim]
//!                  --torque-fraction F [--seconds S])
//!               [--controller stand|sit:AT:SECONDS:KNEE|policy:MLP_FILE|nan-at:T|jump-at:T:JOINT:DELTA]
//!               [--max-command VX:VY:WZ]  (WP8-02: top speeds of the command gate,
//!                default 0.3:0.15:1.0)
//!               [--hold-still AFTER:BLEND]  (WP6-13: stand pose after AFTER s of zero command,
//!                also while no client has commanded yet)
//!               [--command START:END:VX:VY:WZ]... [--state-timeout-ms 500] [--realtime]
//!               [--torque-fraction F] [--action-scale 0.5] [--no-joint-vel-lag]
//!               [--joint-feedback measured|commanded] [--log FILE]
//!               [--command-udp 127.0.0.1:PORT [--command-key KEY_FILE] [--status]]
//! ```
//!
//! Prints a one-line JSON summary on exit. Exit codes: 0 the sim closed the
//! connection (or `--seconds` ran out on hardware), 2 usage or protocol error,
//! 3 state timeout (watchdog; on hardware also a servo that stops answering).
//!
//! Hardware mode (WP5-03) replaces the sim bridge with the STS bus: the joint
//! contract comes from a `Hello` file (`scripts/export_hello.py`), states from
//! `hwstate::HwSource` through the joint map, actions go out as servo goals. It
//! always paces at the control rate and requires an explicit torque fraction
//! (S-5). `--imu upright` reports upright, so the tilt fault cannot fire: it is
//! for a robot on a stand only. `--imu mpu6050:/dev/i2c-1[:MOUNT]` reads an
//! MPU6050 (`mpu6050.rs`, WP5-07; MOUNT maps chip to body axes, e.g. `-y,x,z`,
//! default `x,y,z`; the robot must be still at start for the gyro bias), and
//! `mpu6050:sim` runs the same driver on a simulated level chip (CI). `--hw-sim`
//! runs the same path on the simulated bus (CI). Nothing here has run on a
//! real servo; first use is Phase 5 stage 4 with the owner's approval.
//!
//! `--servos pwm` is the DS3218MG build (G4.5, WP5-09): the device is the UART
//! to the RP2040 safety supervisor (`pwmlink`, ADR-0015) instead of the STS
//! bus, no joint map is used (the MCU holds the pulse calibration), and the
//! state's joint terms are the commanded targets, so it is meant with
//! `--joint-feedback commanded`. `--hw-sim` then runs the MCU's own
//! `supervisor-core` logic behind the link.
//!
//! `--status` sends one status packet per period to the peer that commands the
//! robot (`status.rs`, ADR-0016), after the action. `--tof` reads VL53L0X range
//! sensors for it (`vl53l0x.rs`), e.g. `vl53l0x:/dev/i2c-1:/dev/gpiochip0:17,27,22`:
//! PINs are the XSHUT line offsets, the right-hand sensor first. They are read
//! after the action too, one per period, so they are used from the next period
//! on. Against the sim bridge the ranges come with the state.

use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind};
use std::net::TcpStream;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use biped_runtime::auth::random_u64;
use biped_runtime::channel::{load_key, ChannelStats, CommandChannel};
use biped_runtime::controller::{Controller, FaultInjector, HoldStill, Injected, Sit, Stand};
use biped_runtime::gate::{Command, CommandGate, GateLimits};
use biped_runtime::hwstate::{HwSource, Imu, UprightImu};
use biped_runtime::jointmap::{JointMap, BIPED_V1_JOINTS};
use biped_runtime::mlp::Mlp;
use biped_runtime::mpu6050::{self, LinuxI2c, Mount, Mpu6050, Mpu6050Imu, SimI2c};
use biped_runtime::pacer::Pacer;
use biped_runtime::policy::{JointFeedback, Policy, DEFAULT_ACTION_SCALE};
use biped_runtime::protocol::{Action, Hello, HelloFrame, State, StateFrame};
use biped_runtime::pwmlink::{PwmSource, SimMcu};
use biped_runtime::safety::{SafetyLimits, Supervisor, FAULT_STATE_TIMEOUT, N_EVENTS, N_FAULTS};
use biped_runtime::status::Status;
use biped_runtime::sts::{self, addr};
use biped_runtime::stsbus::{open_device, Bus, Port, SimPort};
use biped_runtime::telemetry::{Log, Record};
use biped_runtime::vl53l0x::{LinuxGpio, SimTof, TofArray, MAX_SENSORS};

struct Scheduled {
    start: f64,
    end: f64,
    cmd: Command,
}

struct Args {
    connect: String,
    controller: String,
    commands: Vec<Scheduled>,
    state_timeout: Duration,
    realtime: bool,
    torque_fraction: Option<f64>,
    action_scale: f64,
    joint_vel_lag: bool,
    joint_feedback: JointFeedback,
    log: Option<String>,
    command_udp: Option<String>,
    command_key: Option<String>,
    status: bool,
    device: Option<String>,
    hw_sim: bool,
    hello: Option<String>,
    map: Option<String>,
    imu: Option<String>,
    tof: Option<String>,
    seconds: Option<f64>,
    pwm: bool,
    hold_still: Option<(f64, f64)>,
    gate: GateLimits,
}

fn floats(s: &str, n: usize) -> Result<Vec<f64>, String> {
    let v: Result<Vec<f64>, _> = s.split(':').map(str::parse::<f64>).collect();
    match v {
        Ok(v) if v.len() == n => Ok(v),
        _ => Err(format!("expected {n} numbers separated by ':' in {s:?}")),
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        connect: String::new(),
        controller: "stand".into(),
        commands: Vec::new(),
        state_timeout: Duration::from_millis(500),
        realtime: false,
        torque_fraction: None,
        action_scale: DEFAULT_ACTION_SCALE,
        joint_vel_lag: true,
        joint_feedback: JointFeedback::Measured,
        log: None,
        command_udp: None,
        command_key: None,
        status: false,
        device: None,
        hw_sim: false,
        hello: None,
        map: None,
        imu: None,
        tof: None,
        seconds: None,
        pwm: false,
        hold_still: None,
        gate: GateLimits::default(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--connect" => a.connect = value()?,
            "--controller" => a.controller = value()?,
            "--hold-still" => {
                let v = floats(&value()?, 2)?;
                a.hold_still = Some((v[0], v[1]));
            }
            "--max-command" => {
                let v = floats(&value()?, 3)?;
                a.gate = GateLimits::with_max(Command {
                    vx: v[0],
                    vy: v[1],
                    wz: v[2],
                })?;
            }
            "--command" => {
                let v = floats(&value()?, 5)?;
                a.commands.push(Scheduled {
                    start: v[0],
                    end: v[1],
                    cmd: Command {
                        vx: v[2],
                        vy: v[3],
                        wz: v[4],
                    },
                });
            }
            "--state-timeout-ms" => {
                let ms = value()?.parse::<u64>().map_err(|e| e.to_string())?;
                a.state_timeout = Duration::from_millis(ms.max(1));
            }
            "--realtime" => a.realtime = true,
            "--no-joint-vel-lag" => a.joint_vel_lag = false,
            "--joint-feedback" => a.joint_feedback = value()?.parse()?,
            "--torque-fraction" => {
                let f = value()?.parse::<f64>().map_err(|e| e.to_string())?;
                if !(f > 0.0 && f <= 1.0) {
                    return Err("--torque-fraction must be in (0, 1]".into());
                }
                a.torque_fraction = Some(f);
            }
            "--log" => a.log = Some(value()?),
            "--command-udp" => a.command_udp = Some(value()?),
            "--command-key" => a.command_key = Some(value()?),
            "--status" => a.status = true,
            "--device" => a.device = Some(value()?),
            "--hw-sim" => a.hw_sim = true,
            "--hello" => a.hello = Some(value()?),
            "--map" => a.map = Some(value()?),
            "--imu" => a.imu = Some(value()?),
            "--tof" => a.tof = Some(value()?),
            "--servos" => {
                a.pwm = match value()?.as_str() {
                    "sts" => false,
                    "pwm" => true,
                    v => return Err(format!("--servos must be sts or pwm, not {v:?}")),
                }
            }
            "--seconds" => {
                let s = value()?.parse::<f64>().map_err(|e| e.to_string())?;
                if !(s > 0.0 && s.is_finite()) {
                    return Err("--seconds must be > 0".into());
                }
                a.seconds = Some(s);
            }
            "--action-scale" => a.action_scale = value()?.parse::<f64>().map_err(|e| e.to_string())?,
            _ => return Err(format!("unknown argument {flag:?}")),
        }
    }
    if a.command_key.is_some() && a.command_udp.is_none() {
        return Err("--command-key needs --command-udp".into());
    }
    if a.status && a.command_udp.is_none() {
        return Err("--status needs --command-udp".into());
    }
    let hardware = a.device.is_some() || a.hw_sim;
    if [!a.connect.is_empty(), a.device.is_some(), a.hw_sim]
        .iter()
        .filter(|&&x| x)
        .count()
        != 1
    {
        return Err("give exactly one of --connect HOST:PORT, --device DEV or --hw-sim".into());
    }
    if hardware {
        if a.hello.is_none() || (a.map.is_none() && !a.pwm) {
            return Err("hardware mode needs --hello FILE and --map FILE".into());
        }
        if a.pwm && a.map.is_some() {
            return Err("--map is for the STS bus; the PWM supervisor holds its own calibration".into());
        }
        match a.imu.as_deref() {
            Some("upright") => {}
            Some(spec) if spec.starts_with("mpu6050:") => {
                imu_mount(spec)?;
            }
            _ => {
                return Err("hardware mode needs --imu upright (robot on a stand) or --imu mpu6050:DEV[:MOUNT]".into())
            }
        }
        if let Some(spec) = &a.tof {
            tof_spec(spec)?;
        }
        if a.torque_fraction.is_none() {
            return Err("hardware mode needs an explicit --torque-fraction (S-5)".into());
        }
        a.realtime = true;
    } else if a.tof.is_some() {
        return Err("--tof is for hardware mode; the sim bridge sends its own ranges".into());
    } else if a.hello.is_some() || a.map.is_some() || a.imu.is_some() || a.seconds.is_some() || a.pwm {
        return Err("--hello, --map, --imu, --servos and --seconds are for hardware mode".into());
    }
    Ok(a)
}

fn make_controller(
    spec: &str,
    hello: &Hello,
    action_scale: f64,
    joint_vel_lag: bool,
    joint_feedback: JointFeedback,
) -> Result<Box<dyn Controller>, String> {
    let stand = Stand::new(hello);
    let (kind, rest) = spec.split_once(':').unwrap_or((spec, ""));
    Ok(match kind {
        "stand" => Box::new(stand),
        "sit" => {
            let v = floats(rest, 3)?;
            Box::new(Sit::new(hello, v[0], v[1], v[2])?)
        }
        "policy" => {
            let buf = std::fs::read(rest).map_err(|e| format!("policy {rest:?}: {e}"))?;
            let mlp = Mlp::from_bytes(&buf).map_err(|e| format!("policy {rest:?}: {e}"))?;
            Box::new(
                Policy::new(mlp, hello, action_scale)?
                    .with_joint_vel_lag(joint_vel_lag)
                    .with_joint_feedback(joint_feedback),
            )
        }
        "nan-at" => {
            let v = floats(rest, 1)?;
            Box::new(FaultInjector {
                inner: stand,
                at: v[0],
                fault: Injected::NonFinite,
            })
        }
        "jump-at" => {
            let v = floats(rest, 3)?;
            let joint = v[1] as usize;
            if joint >= hello.joints.len() {
                return Err(format!("joint {joint} out of range"));
            }
            Box::new(FaultInjector {
                inner: stand,
                at: v[0],
                fault: Injected::Jump { joint, delta: v[2] },
            })
        }
        _ => return Err(format!("unknown controller {spec:?}")),
    })
}

#[derive(Default)]
struct Stats {
    periods: u64,
    compute_max_us: u128,
    compute_sum_us: u128,
    period_max_us: u128,
    deadline_misses: u64,
    log_records: u64,
    log_write_errors: u64,
    channel: ChannelStats,
}

const FAULT_NAMES: [&str; N_FAULTS] = [
    "tilt",
    "overspeed",
    "nonfinite_state",
    "state_timeout",
    "estop",
    "undervoltage",
    "overtemperature",
];
const EVENT_NAMES: [&str; N_EVENTS] = [
    "nonfinite_target",
    "position_clamp",
    "slew_limit",
    "torque_clamp",
    "derate",
];

fn summary(exit: &str, s: &Stats, sup: &Supervisor, gate: &CommandGate) -> String {
    let mean = if s.periods > 0 {
        s.compute_sum_us as f64 / s.periods as f64
    } else {
        0.0
    };
    let faults: Vec<String> = FAULT_NAMES
        .iter()
        .zip(sup.first_fault_step)
        .map(|(n, v)| format!("\"{n}\":{}", v.map_or("null".to_string(), |x| x.to_string())))
        .collect();
    let events: Vec<String> = EVENT_NAMES
        .iter()
        .zip(sup.event_counts)
        .map(|(n, c)| format!("\"{n}\":{c}"))
        .collect();
    format!(
        concat!(
            "{{\"exit\":\"{}\",\"periods\":{},\"compute_mean_us\":{:.1},\"compute_max_us\":{},",
            "\"period_max_us\":{},\"deadline_misses\":{},\"latched\":{},",
            "\"first_fault_step\":{{{}}},\"events\":{{{}}},\"gate_rejected\":{},",
            "\"log_records\":{},\"log_write_errors\":{},",
            "\"channel\":{{\"accepted\":{},\"malformed\":{},\"unauthenticated\":{},\"stale\":{},",
            "\"foreign\":{},\"hellos\":{},\"status_sent\":{},\"status_errors\":{}}}}}"
        ),
        exit,
        s.periods,
        mean,
        s.compute_max_us,
        s.period_max_us,
        s.deadline_misses,
        sup.latched,
        faults.join(","),
        events.join(","),
        gate.rejected,
        s.log_records,
        s.log_write_errors,
        s.channel.accepted,
        s.channel.malformed,
        s.channel.unauthenticated,
        s.channel.stale,
        s.channel.foreign,
        s.channel.hellos,
        s.channel.status_sent,
        s.channel.status_errors,
    )
}

/// What the loop gets from the robot (or the sim playing it) each period.
enum Next {
    /// The state and the range sensors' values (m, NaN = no fresh reading).
    State(State, Vec<f64>),
    /// The sim closed the connection, or the hardware run's time is up.
    Closed,
    /// No fresh state in time (watchdog), with the reason.
    Timeout(String),
}

trait Link {
    fn next(&mut self) -> Result<Next, String>;
    fn send(&mut self, action: &Action) -> Result<(), String>;
    /// Slow sensor I/O, after the action is out; its results come with the
    /// next state.
    fn poll_ranges(&mut self) {}
    /// False when the state's temperature is a placeholder, not a measurement.
    fn measures_temperature(&self) -> bool {
        true
    }
    /// Summary `exit` name for `Next::Closed`.
    fn closed_name(&self) -> &'static str;
}

struct SimLink {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    n: usize,
    n_ranges: usize,
}

impl Link for SimLink {
    fn next(&mut self) -> Result<Next, String> {
        match StateFrame::read(&mut self.reader, self.n, self.n_ranges) {
            Ok(f) => Ok(Next::State(f.state, f.ranges)),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(Next::Closed),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                Ok(Next::Timeout("no state from the sim".into()))
            }
            Err(e) => Err(format!("state: {e}")),
        }
    }

    fn send(&mut self, action: &Action) -> Result<(), String> {
        action.write(&mut self.writer).map_err(|e| format!("action: {e}"))
    }

    fn closed_name(&self) -> &'static str {
        "sim_closed"
    }
}

/// The device and axis mount of an `mpu6050:DEV[:MOUNT]` spec.
fn imu_mount(spec: &str) -> Result<(&str, Mount), String> {
    let rest = spec.strip_prefix("mpu6050:").unwrap_or(spec);
    let (dev, mount) = match rest.split_once(':') {
        Some((d, m)) => (d, Mount::parse(m)?),
        None => (rest, Mount::IDENTITY),
    };
    if dev.is_empty() {
        return Err("--imu mpu6050 needs a device, e.g. mpu6050:/dev/i2c-1".into());
    }
    Ok((dev, mount))
}

/// Gyro bias samples at start (~0.1 s of reads; the robot must be still).
const IMU_BIAS_SAMPLES: usize = 100;

fn open_imu(spec: &str) -> Result<Box<dyn Imu>, String> {
    if spec == "upright" {
        return Ok(Box::new(UprightImu));
    }
    let (dev, mount) = imu_mount(spec)?;
    let addr = mpu6050::DEFAULT_ADDR;
    let imu: Box<dyn Imu> = if dev == "sim" {
        let mut bus = SimI2c::mpu(addr, 0x68);
        bus.set_sample(addr, [0, 0, 8192], [0, 0, 0]);
        Box::new(Mpu6050Imu::new(Mpu6050::open(bus, addr, mount, IMU_BIAS_SAMPLES)?)?)
    } else {
        let bus = LinuxI2c::open(dev)?;
        Box::new(Mpu6050Imu::new(Mpu6050::open(bus, addr, mount, IMU_BIAS_SAMPLES)?)?)
    };
    Ok(imu)
}

/// A parsed `--tof` value.
#[derive(Debug, PartialEq)]
enum TofSpec<'a> {
    Sim,
    Chips {
        i2c: &'a str,
        gpio: &'a str,
        pins: Vec<u32>,
    },
}

fn tof_spec(spec: &str) -> Result<TofSpec<'_>, String> {
    let usage = || format!("--tof {spec:?}: expected vl53l0x:I2C_DEV:GPIOCHIP:PIN,PIN,PIN or vl53l0x:sim");
    let parts: Vec<&str> = spec.strip_prefix("vl53l0x:").ok_or_else(usage)?.split(':').collect();
    let (i2c, gpio, list) = match parts[..] {
        ["sim"] => return Ok(TofSpec::Sim),
        [i2c, gpio, list] if !i2c.is_empty() && !gpio.is_empty() => (i2c, gpio, list),
        _ => return Err(usage()),
    };
    let mut pins: Vec<u32> = Vec::new();
    for p in list.split(',') {
        let pin = p
            .parse()
            .map_err(|_| format!("--tof {spec:?}: bad XSHUT pin {p:?} (a GPIO line number)"))?;
        if pins.contains(&pin) {
            return Err(format!("--tof {spec:?}: pin {pin} is used twice"));
        }
        pins.push(pin);
    }
    if pins.len() > MAX_SENSORS {
        return Err(format!("--tof {spec:?}: at most {MAX_SENSORS} sensors"));
    }
    Ok(TofSpec::Chips { i2c, gpio, pins })
}

/// `--tof vl53l0x:sim`: three sensors that see something at 0.8 m.
const SIM_TOF_MM: u16 = 800;

fn open_tof(spec: Option<&str>) -> Result<Option<TofArray>, String> {
    let Some(spec) = spec else { return Ok(None) };
    let tof = match tof_spec(spec)? {
        TofSpec::Sim => {
            let sim = SimTof::new(3, SIM_TOF_MM);
            let pins = sim.pins();
            TofArray::open(Box::new(sim), Box::new(pins))
        }
        // Its own handle on the bus the IMU uses; the loop uses one at a time.
        TofSpec::Chips { i2c, gpio, pins } => LinuxI2c::open(i2c)
            .and_then(|bus| Ok((bus, LinuxGpio::open(gpio, &pins)?)))
            .and_then(|(bus, pins)| TofArray::open(Box::new(bus), Box::new(pins))),
    };
    tof.map(Some).map_err(|e| format!("tof: {e}"))
}

/// A hardware backend: the STS bus (`HwSource`) or the PWM supervisor MCU
/// (`PwmSource`).
trait Robot {
    fn read(&mut self) -> Result<State, String>;
    fn apply(&mut self, action: &Action) -> Result<(), String>;
    fn measures_temperature(&self) -> bool {
        true
    }
}

impl<P: Port, I: Imu> Robot for HwSource<P, I> {
    fn read(&mut self) -> Result<State, String> {
        HwSource::read(self, false).map_err(|e| e.to_string())
    }

    fn apply(&mut self, action: &Action) -> Result<(), String> {
        HwSource::apply(self, action).map_err(|e| e.to_string())
    }
}

impl<P: Port, I: Imu> Robot for PwmSource<P, I> {
    fn read(&mut self) -> Result<State, String> {
        PwmSource::read(self)
    }

    fn apply(&mut self, action: &Action) -> Result<(), String> {
        PwmSource::apply(self, action)
    }

    fn measures_temperature(&self) -> bool {
        false // `pwmlink::NO_TEMPERATURE`
    }
}

struct HwLink<R: Robot> {
    hw: R,
    tof: Option<TofArray>,
    end: Option<Instant>,
}

impl<R: Robot> Link for HwLink<R> {
    fn next(&mut self) -> Result<Next, String> {
        if self.end.is_some_and(|e| Instant::now() >= e) {
            // Time is up: limp, then report a clean end.
            let off = Action {
                step: 0,
                torque_enable: false,
                fault_bits: 0,
                targets: Vec::new(),
            };
            self.hw.apply(&off).map_err(|e| format!("torque off: {e}"))?;
            return Ok(Next::Closed);
        }
        match self.hw.read() {
            Ok(s) => {
                let ranges = self.tof.as_ref().map_or(Vec::new(), |t| t.ranges(Instant::now()));
                Ok(Next::State(s, ranges))
            }
            Err(e) => Ok(Next::Timeout(e)),
        }
    }

    fn send(&mut self, action: &Action) -> Result<(), String> {
        self.hw.apply(action).map_err(|e| format!("action: {e}"))
    }

    fn poll_ranges(&mut self) {
        if let Some(t) = self.tof.as_mut() {
            t.poll(Instant::now());
        }
    }

    fn measures_temperature(&self) -> bool {
        self.hw.measures_temperature()
    }

    fn closed_name(&self) -> &'static str {
        "duration"
    }
}

/// A simulated bus with every joint's servo at its centre, 7.4 V, 30 deg C.
fn sim_port(ids: &[u8]) -> SimPort {
    let mut bus = sts::SimBus::new(ids);
    for (_, t) in bus.tables.iter_mut() {
        t[addr::PRESENT_POSITION as usize..][..2].copy_from_slice(&2048u16.to_le_bytes());
        t[addr::PRESENT_VOLTAGE as usize] = 74;
        t[addr::PRESENT_TEMPERATURE as usize] = 30;
    }
    SimPort::new(bus)
}

fn end_time(args: &Args) -> Option<Instant> {
    args.seconds.map(|s| Instant::now() + Duration::from_secs_f64(s))
}

fn hw_link<P: Port + 'static>(args: &Args, port: P, map: JointMap) -> Result<Box<dyn Link>, String> {
    let imu = open_imu(args.imu.as_deref().expect("checked in parse_args")).map_err(|e| format!("imu: {e}"))?;
    let tof = open_tof(args.tof.as_deref())?; // before the servo link: a missing sensor stops here
    let hw = HwSource::new(Bus::new(port), map, imu).map_err(|e| format!("servo bus: {e}"))?;
    Ok(Box::new(HwLink {
        hw,
        tof,
        end: end_time(args),
    }))
}

fn pwm_link<P: Port + 'static>(args: &Args, port: P, hello: &Hello) -> Result<Box<dyn Link>, String> {
    let imu = open_imu(args.imu.as_deref().expect("checked in parse_args")).map_err(|e| format!("imu: {e}"))?;
    let tof = open_tof(args.tof.as_deref())?; // before the servo link: a missing sensor stops here
    let default: Vec<f64> = hello.joints.iter().map(|j| j.default).collect();
    let hw = PwmSource::new(port, imu, &default, hello.control_dt)?;
    if !hw.mcu_tilt_sensor() {
        eprintln!("biped-runtime: the supervisor MCU has no tilt sensor (S-2 tilt stop off): stand work only");
    }
    Ok(Box::new(HwLink {
        hw,
        tof,
        end: end_time(args),
    }))
}

fn open_link(args: &Args) -> Result<(Hello, Box<dyn Link>), String> {
    if !args.connect.is_empty() {
        let stream = TcpStream::connect(&args.connect).map_err(|e| format!("connect: {e}"))?;
        stream.set_nodelay(true).map_err(|e| e.to_string())?;
        let writer = stream.try_clone().map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(stream);
        let HelloFrame { hello, n_ranges } = HelloFrame::read(&mut reader).map_err(|e| format!("hello: {e}"))?;
        reader
            .get_ref()
            .set_read_timeout(Some(args.state_timeout))
            .map_err(|e| e.to_string())?;
        let n = hello.joints.len();
        return Ok((
            hello,
            Box::new(SimLink {
                reader,
                writer,
                n,
                n_ranges,
            }),
        ));
    }
    let path = args.hello.as_deref().expect("checked in parse_args");
    let mut f = File::open(path).map_err(|e| format!("hello {path:?}: {e}"))?;
    // The joint contract only: on hardware the ranges come from `--tof`.
    let hello = HelloFrame::read(&mut f)
        .map_err(|e| format!("hello {path:?}: {e}"))?
        .hello;
    if args.pwm {
        let link = match &args.device {
            Some(dev) => pwm_link(args, open_device(dev).map_err(|e| format!("{dev}: {e}"))?, &hello)?,
            None => pwm_link(args, SimMcu::ds3218(), &hello)?,
        };
        return Ok((hello, link));
    }
    let path = args.map.as_deref().expect("checked in parse_args");
    let text = std::fs::read_to_string(path).map_err(|e| format!("map {path:?}: {e}"))?;
    let map = JointMap::parse(&text, &BIPED_V1_JOINTS).map_err(|e| format!("map {path:?}: {e}"))?;
    if map.joints.len() != hello.joints.len() {
        return Err("the hello file and the joint map have different joint counts".into());
    }
    let link = match &args.device {
        Some(dev) => hw_link(args, open_device(dev).map_err(|e| format!("{dev}: {e}"))?, map)?,
        None => {
            let port = sim_port(&map.ids());
            hw_link(args, port, map)?
        }
    };
    Ok((hello, link))
}

fn run(args: &Args) -> Result<ExitCode, String> {
    let (hello, mut link) = open_link(args)?;
    let dt = hello.control_dt;
    let mut controller = make_controller(
        &args.controller,
        &hello,
        args.action_scale,
        args.joint_vel_lag,
        args.joint_feedback,
    )?;
    if let Some((after, blend)) = args.hold_still {
        controller = Box::new(HoldStill::new(controller, &hello, after, blend)?);
    }
    let mut gate = CommandGate::new(args.gate);
    let mut sup = Supervisor::new(
        &hello,
        SafetyLimits {
            torque_fraction: args.torque_fraction,
            ..SafetyLimits::default()
        },
    );
    let mut log = match &args.log {
        Some(path) => {
            let f = File::create(path).map_err(|e| format!("log {path:?}: {e}"))?;
            Some(Log::new(BufWriter::new(f), &hello).map_err(|e| format!("log {path:?}: {e}"))?)
        }
        None => None,
    };
    let mut channel = match &args.command_udp {
        Some(a) => {
            let key = args.command_key.as_deref().map(load_key).transpose()?;
            let session = random_u64().map_err(|e| format!("session nonce: {e}"))?;
            let ch = CommandChannel::bind(a, key, session)?;
            if let Ok(local) = ch.local_addr() {
                eprintln!("biped-runtime: command channel on udp://{local}");
            }
            Some(ch)
        }
        None => None,
    };
    let mut stats = Stats::default();
    let mut t0: Option<Instant> = None;
    let mut last_step = 0u64;
    let mut prev_start: Option<Instant> = None;
    let mut pacer = Pacer::new(Duration::from_secs_f64(dt));
    // The last period's status, for the final packet of a run.
    let mut last_status: Option<Status> = None;
    loop {
        let (state, ranges) = match link.next()? {
            Next::State(s, r) => (s, r),
            Next::Closed => {
                if args.connect.is_empty() {
                    send_final_status(&mut channel, &mut stats, last_status, sup.latched);
                }
                close_log(&mut log, &mut stats);
                println!("{}", summary(link.closed_name(), &stats, &sup, &gate));
                return Ok(ExitCode::SUCCESS);
            }
            Next::Timeout(why) => {
                // Watchdog: no fresh state. Latch and send torque off once (best effort).
                eprintln!("biped-runtime: state timeout: {why}");
                sup.latch(FAULT_STATE_TIMEOUT, last_step + 1);
                let off = sup.filter_off();
                let _ = link.send(&Action {
                    step: last_step + 1,
                    torque_enable: false,
                    fault_bits: sup.latched,
                    targets: off,
                });
                send_final_status(&mut channel, &mut stats, last_status, sup.latched);
                close_log(&mut log, &mut stats);
                println!("{}", summary("state_timeout", &stats, &sup, &gate));
                return Ok(ExitCode::from(3));
            }
        };
        let start = Instant::now();
        if let Some(p) = prev_start {
            stats.period_max_us = stats.period_max_us.max(start.duration_since(p).as_micros());
        }
        prev_start = Some(start);
        last_step = state.step;
        for c in &args.commands {
            if c.start <= state.time && state.time < c.end {
                gate.submit(state.time, c.cmd);
            }
        }
        if let Some(ch) = channel.as_mut() {
            if let Some(c) = ch.poll() {
                gate.submit(state.time, c);
            }
            stats.channel = ch.filter.stats;
        }
        let cmd = gate.output(state.time, dt);
        controller.waiting(channel.as_ref().is_some_and(|ch| ch.filter.peer().is_none()));
        let wanted = controller.targets(&state, cmd);
        let out = sup.filter(&state, &wanted, dt);
        let action = Action {
            step: state.step,
            torque_enable: out.torque_enable,
            fault_bits: out.bits,
            targets: out.targets,
        };
        link.send(&action)?;
        controller.sent(&action.targets);
        let compute = start.elapsed();
        if let Some(ch) = channel.as_mut().filter(|_| args.status) {
            let status = Status {
                step: state.step,
                time: state.time,
                quat: state.quat,
                gyro: state.gyro,
                cmd,
                bus_voltage: state.bus_voltage,
                // The host must not show a placeholder as a healthy servo.
                max_temperature: if link.measures_temperature() {
                    state.max_temperature
                } else {
                    f64::NAN
                },
                bits: action.fault_bits,
                torque_enable: action.torque_enable,
                ranges,
            };
            ch.send_status(&status);
            stats.channel = ch.filter.stats;
            last_status = Some(status);
        }
        link.poll_ranges();
        if let Some(l) = log.as_mut() {
            // After the action is sent, so logging never delays it.
            let t0 = *t0.get_or_insert(start);
            l.record(&Record {
                state: &state,
                wall: start.duration_since(t0).as_secs_f64(),
                compute_us: compute.as_micros().min(u32::MAX as u128) as u32,
                cmd,
                wanted: &wanted,
                targets: &action.targets,
                torque_enable: action.torque_enable,
                bits: action.fault_bits,
            });
        }
        stats.periods += 1;
        stats.compute_sum_us += compute.as_micros();
        stats.compute_max_us = stats.compute_max_us.max(compute.as_micros());
        if args.realtime {
            // Absolute schedule: the wait for the next state counts towards the
            // period (relative sleeping added it on top: ~40 Hz on a loaded M5, MAC-09).
            if let Some(rest) = pacer.wait_time(start, Instant::now()) {
                std::thread::sleep(rest);
            }
            stats.deadline_misses = pacer.misses;
        }
    }
}

/// One last status with torque off, so the host learns why the packets stop.
/// `last` is `None` without `--status`. The ranges are no longer fresh.
fn send_final_status(channel: &mut Option<CommandChannel>, stats: &mut Stats, last: Option<Status>, latched: u32) {
    if let (Some(ch), Some(mut s)) = (channel.as_mut(), last) {
        s.torque_enable = false;
        s.bits = latched;
        s.cmd = Command::default();
        s.ranges.fill(f64::NAN);
        ch.send_status(&s);
        stats.channel = ch.filter.stats;
    }
}

fn close_log(log: &mut Option<Log<BufWriter<File>>>, stats: &mut Stats) {
    if let Some(l) = log.as_mut() {
        l.finish();
        stats.log_records = l.records;
        stats.log_write_errors = l.write_errors;
    }
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("biped-runtime: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("biped-runtime: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(ids_on_bus: &[u8]) -> HwLink<HwSource<SimPort, Box<dyn Imu>>> {
        let text = include_str!("../../hardware/calibration/biped_v1_joints.example.txt");
        let map = JointMap::parse(text, &BIPED_V1_JOINTS).unwrap();
        let imu: Box<dyn Imu> = Box::new(UprightImu);
        let mut hw = HwSource::new(Bus::new(sim_port(&map.ids())), map, imu).unwrap();
        hw.bus.port.bus.tables.retain(|(id, _)| ids_on_bus.contains(id));
        HwLink {
            hw,
            tof: None,
            end: None,
        }
    }

    #[test]
    fn a_silent_servo_is_a_state_timeout() {
        let all: Vec<u8> = (1..=10).collect();
        assert!(matches!(link(&all).next(), Ok(Next::State(..))));
        let mut l = link(&[1, 2, 3]);
        match l.next() {
            Ok(Next::Timeout(why)) => assert!(why.contains('4'), "{why}"),
            _ => panic!("expected a timeout"),
        }
    }

    #[test]
    fn end_of_run_switches_torque_off() {
        let all: Vec<u8> = (1..=10).collect();
        let mut l = link(&all);
        l.send(&Action {
            step: 0,
            torque_enable: true,
            fault_bits: 0,
            targets: vec![0.0; 10],
        })
        .unwrap();
        assert_eq!(l.hw.torque_on(), Some(true));
        l.end = Some(Instant::now());
        assert!(matches!(l.next(), Ok(Next::Closed)));
        assert_eq!(l.hw.torque_on(), Some(false));
        let t = &l.hw.bus.port.bus.tables;
        assert!(t.iter().all(|(_, r)| r[addr::TORQUE_ENABLE as usize] == 0));
    }

    #[test]
    fn ranges_read_after_the_action_come_with_the_next_state() {
        let all: Vec<u8> = (1..=10).collect();
        let mut l = link(&all);
        assert!(matches!(l.next(), Ok(Next::State(_, r)) if r.is_empty()));
        l.tof = open_tof(Some("vl53l0x:sim")).unwrap();
        for k in 0..4 {
            let Ok(Next::State(_, r)) = l.next() else {
                panic!("no state")
            };
            assert_eq!(r.len(), 3);
            assert_eq!(r.iter().filter(|v| **v == 0.8).count(), k.min(3), "{r:?}");
            l.poll_ranges();
        }
    }

    #[test]
    fn a_pwm_build_does_not_claim_a_temperature() {
        assert!(link(&(1..=10).collect::<Vec<u8>>()).measures_temperature());
        let imu: Box<dyn Imu> = Box::new(UprightImu);
        let hw = PwmSource::new(SimMcu::ds3218(), imu, &[0.0; 10], 0.02).unwrap();
        let l = HwLink {
            hw,
            tof: None,
            end: None,
        };
        assert!(!l.measures_temperature());
    }

    #[test]
    fn tof_specs() {
        assert_eq!(tof_spec("vl53l0x:sim"), Ok(TofSpec::Sim));
        assert_eq!(
            tof_spec("vl53l0x:/dev/i2c-1:/dev/gpiochip0:17,27,22"),
            Ok(TofSpec::Chips {
                i2c: "/dev/i2c-1",
                gpio: "/dev/gpiochip0",
                pins: vec![17, 27, 22]
            })
        );
        for (bad, why) in [
            ("sim", "expected"),
            ("vl53l1x:sim", "expected"),
            ("vl53l0x:", "expected"),
            ("vl53l0x:/dev/i2c-1", "expected"),
            ("vl53l0x:/dev/i2c-1:17,27,22", "expected"),
            ("vl53l0x::/dev/gpiochip0:17", "expected"),
            ("vl53l0x:/dev/i2c-1:/dev/gpiochip0:", "bad XSHUT pin"),
            ("vl53l0x:/dev/i2c-1:/dev/gpiochip0:17,-2", "bad XSHUT pin"),
            ("vl53l0x:/dev/i2c-1:/dev/gpiochip0:17,27,17", "twice"),
            ("vl53l0x:/dev/i2c-1:/dev/gpiochip0:1,2,3,4,5,6,7,8,9", "at most"),
        ] {
            let e = tof_spec(bad).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }
}
