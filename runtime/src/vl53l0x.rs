//! VL53L0X time-of-flight range sensors on the IMU's I2C bus (ADR-0016, BOM
//! item 12): one distance per sensor for the status packet. The gate, the
//! policy and the supervisor never see them.
//!
//! - `Pins` drives the XSHUT lines: `LinuxGpio` through the GPIO character
//!   device (v2 ioctls, Linux only), `SimPins` for tests.
//! - `TofArray::open` holds every sensor in reset, then wakes them one at a
//!   time and moves each from the shared address 0x29 to 0x30 + index.
//! - `TofArray::poll` talks to at most one sensor per call, so the bus time per
//!   control period does not grow with the number of sensors.
//!
//! Written from register facts (addresses, bits, status codes), not from ST's
//! or Pololu's code. ST's default tuning settings are **not** loaded and the
//! reference SPAD and temperature calibrations are not run, so the chip ranges
//! with its power-up settings: accuracy, maximum range and which status codes
//! open space gives must be measured on the bench before anything relies on
//! them. A sensor that loses power while running comes back at 0x29, asleep,
//! and stays "no reading" until the runtime restarts.
//!
//! Nothing here has run on a real chip or GPIO line (`env: hw` needs the
//! owner's approval).

use crate::mpu6050::{I2c, SimI2c};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// Address of every sensor after reset.
pub const DEFAULT_ADDR: u16 = 0x29;
/// Sensor k is moved to `FIRST_ADDR + k`; clear of the MPU6050 (0x68, 0x69).
pub const FIRST_ADDR: u16 = 0x30;
/// One sensor is read per 20 ms period, so eight are each read every 160 ms;
/// more would go stale between two reads.
pub const MAX_SENSORS: usize = 8;
/// Usable range without the long-range settings (m), as `RangeFan.tof` uses.
pub const MAX_RANGE_M: f64 = 1.2;
/// A reading older than this is reported as NaN (ADR-0016).
pub const STALE: Duration = Duration::from_millis(200);
/// Wait after an XSHUT edge; the chip boots in at most 1.2 ms.
pub const BOOT: Duration = Duration::from_millis(2);

pub mod reg {
    pub const SYSRANGE_START: u8 = 0x00;
    /// Bits 0-2: what raises the interrupt status; 4 = new sample ready.
    pub const INTERRUPT_CONFIG: u8 = 0x0A;
    pub const INTERRUPT_CLEAR: u8 = 0x0B;
    /// Bits 0-2 are non-zero while a new sample waits.
    pub const INTERRUPT_STATUS: u8 = 0x13;
    /// Bits 3-6: status code; the distance (mm, big-endian) is 10 bytes on.
    pub const RANGE_STATUS: u8 = 0x14;
    /// Bit 0: I/O pads at 2.8 V instead of 1.8 V.
    pub const PAD_VOLTAGE: u8 = 0x89;
    pub const I2C_ADDRESS: u8 = 0x8A;
    pub const STOP_VARIABLE: u8 = 0x91;
    pub const MODEL_ID: u8 = 0xC0;
}

pub const MODEL_ID: u8 = 0xEE;
/// `SYSRANGE_START`: measure back to back until stopped.
const BACK_TO_BACK: u8 = 0x02;
/// Opens and closes the register page that holds the stop variable.
const PAGE_OPEN: [[u8; 2]; 3] = [[0x80, 1], [0xFF, 1], [0x00, 0]];
const PAGE_CLOSE: [[u8; 2]; 3] = [[0x00, 1], [0xFF, 0], [0x80, 0]];

/// Metres from one result, or `None` for no reading.
///
/// A completed measurement (code 11) gives its distance, limited to the
/// maximum range. Open space gives no echo (code 4) or an echo at an impossible
/// phase (6, 9), with the distance the chip reports for "nothing there" (~8190
/// mm): that is "nothing in range", the maximum. With those codes and a
/// distance *inside* the range the chip did see something it does not trust,
/// perhaps a dark or thin box, and calling that free would be the dangerous
/// error; it is no reading. So is everything else: hardware faults (1-3), an
/// echo lost in ambient light or too noisy (5, 7), internal limits.
pub fn range_m(status: u8, mm: u16) -> Option<f64> {
    let m = f64::from(mm) / 1000.0;
    match (status >> 3) & 0x0F {
        11 => Some(m.min(MAX_RANGE_M)),
        4 | 6 | 9 if m >= MAX_RANGE_M => Some(MAX_RANGE_M),
        _ => None,
    }
}

fn check_model(bus: &mut dyn I2c, addr: u16) -> Result<(), String> {
    let mut id = [0u8];
    bus.write_read(addr, reg::MODEL_ID, &mut id)?;
    if id[0] != MODEL_ID {
        return Err(format!("model id at {addr:#x} is {:#04x}, not a VL53L0X", id[0]));
    }
    Ok(())
}

/// Moves the one sensor awake at 0x29 to `addr` and starts it ranging.
fn bring_up(bus: &mut dyn I2c, addr: u16) -> Result<(), String> {
    check_model(bus, DEFAULT_ADDR)?;
    bus.write(DEFAULT_ADDR, &[reg::I2C_ADDRESS, addr as u8])?;
    check_model(bus, addr)?;
    let mut b = [0u8];
    bus.write_read(addr, reg::PAD_VOLTAGE, &mut b)?;
    bus.write(addr, &[reg::PAD_VOLTAGE, b[0] | 1])?;
    bus.write(addr, &[reg::INTERRUPT_CONFIG, 4])?;
    bus.write(addr, &[reg::INTERRUPT_CLEAR, 1])?;
    // Continuous ranging wants the stop variable written before the start.
    for w in PAGE_OPEN {
        bus.write(addr, &w)?;
    }
    bus.write_read(addr, reg::STOP_VARIABLE, &mut b)?;
    bus.write(addr, &[reg::STOP_VARIABLE, b[0]])?;
    for w in PAGE_CLOSE {
        bus.write(addr, &w)?;
    }
    bus.write(addr, &[reg::SYSRANGE_START, BACK_TO_BACK])
}

/// The newest result (status byte, mm), or `None` if no new one is ready.
fn read_result(bus: &mut dyn I2c, addr: u16) -> Result<Option<(u8, u16)>, String> {
    let mut ready = [0u8];
    bus.write_read(addr, reg::INTERRUPT_STATUS, &mut ready)?;
    if ready[0] & 0x07 == 0 {
        return Ok(None);
    }
    let mut r = [0u8; 12];
    bus.write_read(addr, reg::RANGE_STATUS, &mut r)?;
    bus.write(addr, &[reg::INTERRUPT_CLEAR, 1])?;
    Ok(Some((r[0], u16::from_be_bytes([r[10], r[11]]))))
}

/// The XSHUT lines, one per sensor. A low line holds its sensor in reset.
pub trait Pins {
    /// GPIO line numbers, for messages; the index is the sensor's.
    fn lines(&self) -> &[u32];
    fn set(&mut self, index: usize, high: bool) -> Result<(), String>;
}

struct Sensor {
    addr: u16,
    /// Last good reading (m) and when it was taken.
    last: Option<(Instant, f64)>,
}

pub struct TofArray {
    bus: Box<dyn I2c>,
    /// Kept: letting the lines go would let XSHUT float.
    _pins: Box<dyn Pins>,
    sensors: Vec<Sensor>,
    next: usize,
}

impl TofArray {
    /// Brings every sensor up. One that does not answer is an error here, so a
    /// wiring fault is found on the bench and not in a mission.
    pub fn open(mut bus: Box<dyn I2c>, mut pins: Box<dyn Pins>) -> Result<Self, String> {
        let lines = pins.lines().to_vec();
        if lines.is_empty() || lines.len() > MAX_SENSORS {
            return Err(format!("1 to {MAX_SENSORS} sensors, not {}", lines.len()));
        }
        let at = |k: usize, e: String| format!("sensor {k} (XSHUT on GPIO {}): {e}", lines[k]);
        for k in 0..lines.len() {
            pins.set(k, false).map_err(|e| at(k, e))?;
        }
        std::thread::sleep(BOOT);
        if check_model(bus.as_mut(), DEFAULT_ADDR).is_ok() {
            return Err(format!(
                "a sensor answers at {DEFAULT_ADDR:#x} with every XSHUT line low: check the XSHUT wiring"
            ));
        }
        let mut sensors = Vec::new();
        for k in 0..lines.len() {
            let addr = FIRST_ADDR + k as u16;
            pins.set(k, true).map_err(|e| at(k, e))?;
            std::thread::sleep(BOOT);
            bring_up(bus.as_mut(), addr).map_err(|e| at(k, e))?;
            sensors.push(Sensor { addr, last: None });
        }
        Ok(TofArray {
            bus,
            _pins: pins,
            sensors,
            next: 0,
        })
    }

    /// Reads the next sensor in turn (three short transfers at most). A bus
    /// error or a failed measurement drops that sensor's reading until a later
    /// turn succeeds; it is never an error for the control loop.
    pub fn poll(&mut self, now: Instant) {
        let n = self.sensors.len();
        let s = &mut self.sensors[self.next];
        self.next = (self.next + 1) % n;
        match read_result(self.bus.as_mut(), s.addr) {
            Ok(Some((status, mm))) => s.last = range_m(status, mm).map(|m| (now, m)),
            Ok(None) => {} // not ready: the last reading ages
            Err(_) => s.last = None,
        }
    }

    /// Metres per sensor, NaN without a reading in the last 200 ms.
    pub fn ranges(&self, now: Instant) -> Vec<f64> {
        self.sensors
            .iter()
            .map(|s| match s.last {
                Some((t, m)) if now.saturating_duration_since(t) <= STALE => m,
                _ => f64::NAN,
            })
            .collect()
    }
}

/// GPIO output lines through the character device (`/dev/gpiochipN`, v2 ioctls,
/// Linux 5.10+). Only built on Linux; elsewhere `open` returns an error.
pub struct LinuxGpio {
    lines: Vec<u32>,
    #[cfg(target_os = "linux")]
    fd: std::os::fd::OwnedFd,
}

/// The parts of `linux/gpio.h` (uAPI v2) used here; sizes checked in a test.
#[cfg(target_os = "linux")]
mod gpio {
    use std::ffi::c_ulong;

    pub const LINES_MAX: usize = 64;
    pub const FLAG_OUTPUT: u64 = 1 << 3;
    /// `_IOWR(0xB4, 0x07, struct gpio_v2_line_request)`
    pub const GET_LINE: c_ulong = 0xC250_B407;
    /// `_IOWR(0xB4, 0x0F, struct gpio_v2_line_values)`
    pub const SET_VALUES: c_ulong = 0xC010_B40F;

    #[repr(C)]
    pub struct LineConfig {
        pub flags: u64,
        pub num_attrs: u32,
        pub padding: [u32; 5],
        /// 10 x `gpio_v2_line_config_attribute` (24 bytes each), unused.
        pub attrs: [[u64; 3]; 10],
    }

    #[repr(C)]
    pub struct LineRequest {
        pub offsets: [u32; LINES_MAX],
        pub consumer: [u8; 32],
        pub config: LineConfig,
        pub num_lines: u32,
        pub event_buffer_size: u32,
        pub padding: [u32; 5],
        pub fd: i32,
    }

    #[repr(C)]
    pub struct LineValues {
        pub bits: u64,
        pub mask: u64,
    }
}

impl LinuxGpio {
    /// Takes `lines` (offsets on the chip) as outputs, all low.
    #[cfg(target_os = "linux")]
    pub fn open(path: &str, lines: &[u32]) -> Result<Self, String> {
        use crate::mpu6050::sys;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        if lines.is_empty() || lines.len() > gpio::LINES_MAX {
            return Err(format!("{path}: {} GPIO lines", lines.len()));
        }
        let chip = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut req = gpio::LineRequest {
            offsets: [0; gpio::LINES_MAX],
            consumer: [0; 32],
            config: gpio::LineConfig {
                flags: gpio::FLAG_OUTPUT, // without a value attribute outputs start low
                num_attrs: 0,
                padding: [0; 5],
                attrs: [[0; 3]; 10],
            },
            num_lines: lines.len() as u32,
            event_buffer_size: 0,
            padding: [0; 5],
            fd: -1,
        };
        req.offsets[..lines.len()].copy_from_slice(lines);
        req.consumer[..13].copy_from_slice(b"biped-runtime");
        // SAFETY: GET_LINE reads and writes one gpio_v2_line_request; `req` has
        // that layout, is initialised and outlives the call on an open chip.
        let rc = unsafe { sys::ioctl(chip.as_raw_fd(), gpio::GET_LINE, &mut req as *mut gpio::LineRequest) };
        if rc < 0 || req.fd < 0 {
            return Err(format!("{path} lines {lines:?}: {}", std::io::Error::last_os_error()));
        }
        // SAFETY: on success the kernel returned a new descriptor in `req.fd`
        // that nothing else owns.
        let fd = unsafe { OwnedFd::from_raw_fd(req.fd) };
        Ok(LinuxGpio {
            lines: lines.to_vec(),
            fd,
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn open(path: &str, _lines: &[u32]) -> Result<Self, String> {
        Err(format!("{path}: the GPIO character device is Linux only"))
    }
}

impl Pins for LinuxGpio {
    fn lines(&self) -> &[u32] {
        &self.lines
    }

    #[cfg(target_os = "linux")]
    fn set(&mut self, index: usize, high: bool) -> Result<(), String> {
        use std::os::fd::AsRawFd;
        // Bit k is the k-th requested line, not the line number.
        let mut v = gpio::LineValues {
            bits: u64::from(high) << index,
            mask: 1 << index,
        };
        // SAFETY: SET_VALUES reads one gpio_v2_line_values; `v` has that layout
        // and outlives the call on the line descriptor owned by `self`.
        let rc = unsafe {
            crate::mpu6050::sys::ioctl(self.fd.as_raw_fd(), gpio::SET_VALUES, &mut v as *mut gpio::LineValues)
        };
        if rc < 0 {
            return Err(format!("set GPIO: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    fn set(&mut self, _index: usize, _high: bool) -> Result<(), String> {
        Err("the GPIO character device is Linux only".into())
    }
}

/// One simulated sensor: a register map that exists while XSHUT is high and
/// answers at 0x29 again after every reset.
struct SimChip {
    regs: SimI2c,
    /// When XSHUT went high; `None` = held in reset.
    awake: Option<Instant>,
    /// Does not answer, whatever XSHUT says.
    dead: bool,
    /// What it measures: status code, mm, and whether results keep coming.
    status: u8,
    mm: u16,
    ready: bool,
}

/// Simulated sensors on one bus with their XSHUT lines; clones share them. It
/// is the bus (`I2c`), and `pins` gives the lines.
#[derive(Clone)]
pub struct SimTof {
    chips: Rc<RefCell<Vec<SimChip>>>,
}

pub struct SimPins {
    chips: Rc<RefCell<Vec<SimChip>>>,
    lines: Vec<u32>,
}

impl SimTof {
    /// `n` sensors that all see something at `mm`.
    pub fn new(n: usize, mm: u16) -> Self {
        let chip = |_| SimChip {
            regs: SimI2c::default(),
            awake: None,
            dead: false,
            status: 11,
            mm,
            ready: true,
        };
        SimTof {
            chips: Rc::new(RefCell::new((0..n).map(chip).collect())),
        }
    }

    pub fn pins(&self) -> SimPins {
        SimPins {
            chips: self.chips.clone(),
            lines: (0..self.chips.borrow().len() as u32).collect(),
        }
    }

    /// Runs `f` on every chip that answers at `addr`. Two at once would garble
    /// a real bus: an error here.
    fn answer<T>(&self, addr: u16, f: impl FnOnce(&mut SimChip) -> Result<T, String>) -> Result<T, String> {
        let mut chips = self.chips.borrow_mut();
        let mut found = chips.iter_mut().filter(|c| {
            let booted = c.awake.is_some_and(|t| t.elapsed() >= Duration::from_micros(1200));
            booted && !c.dead && c.regs.regs.contains_key(&addr)
        });
        let chip = found.next().ok_or(format!("no device at {addr:#x}"))?;
        if found.next().is_some() {
            return Err(format!("two devices at {addr:#x}"));
        }
        f(chip)
    }
}

impl I2c for SimTof {
    fn write(&mut self, addr: u16, bytes: &[u8]) -> Result<(), String> {
        self.answer(addr, |c| {
            c.regs.write(addr, bytes)?;
            if let [reg::I2C_ADDRESS, new] = *bytes {
                let r = c.regs.regs.remove(&addr).expect("checked in answer");
                c.regs.regs.insert(u16::from(new), r);
            }
            Ok(())
        })
    }

    fn write_read(&mut self, addr: u16, reg: u8, buf: &mut [u8]) -> Result<(), String> {
        self.answer(addr, |c| {
            let r = c.regs.regs.get_mut(&addr).expect("checked in answer");
            // Ranging back to back, a new result is always waiting.
            let ranging = r[reg::SYSRANGE_START as usize] == BACK_TO_BACK;
            r[reg::INTERRUPT_STATUS as usize] = if ranging && c.ready { 4 } else { 0 };
            let at = reg::RANGE_STATUS as usize;
            r[at] = c.status << 3;
            r[at + 10..at + 12].copy_from_slice(&c.mm.to_be_bytes());
            c.regs.write_read(addr, reg, buf)
        })
    }
}

impl Pins for SimPins {
    fn lines(&self) -> &[u32] {
        &self.lines
    }

    fn set(&mut self, index: usize, high: bool) -> Result<(), String> {
        let c = &mut self.chips.borrow_mut()[index];
        if !high {
            c.awake = None;
            c.regs.regs.clear();
        } else if c.awake.is_none() {
            let mut r = [0u8; 256];
            r[reg::MODEL_ID as usize] = MODEL_ID;
            c.regs.regs.insert(DEFAULT_ADDR, r);
            c.awake = Some(Instant::now());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(sim: &SimTof) -> Result<TofArray, String> {
        TofArray::open(Box::new(sim.clone()), Box::new(sim.pins()))
    }

    fn ms(k: u64) -> Duration {
        Duration::from_millis(k)
    }

    #[test]
    fn sensors_sharing_an_address_are_moved_apart_one_by_one() {
        let sim = SimTof::new(3, 800);
        // Awake together they collide: the reason for the XSHUT lines. Leave them
        // so, as after a crash; opening resets them.
        for k in 0..3 {
            sim.pins().set(k, true).unwrap();
        }
        std::thread::sleep(BOOT);
        assert!(sim
            .clone()
            .write(DEFAULT_ADDR, &[0])
            .unwrap_err()
            .contains("two devices"));
        open(&sim).unwrap();
        for (k, c) in sim.chips.borrow().iter().enumerate() {
            let addr = FIRST_ADDR + k as u16;
            assert_eq!(c.regs.regs.keys().collect::<Vec<_>>(), [&addr], "sensor {k}");
            // The readdress is the only write a sensor ever sees at 0x29.
            let w = &c.regs.writes;
            let at_default: Vec<_> = w.iter().filter(|(a, _)| *a == DEFAULT_ADDR).collect();
            assert_eq!(at_default, [&(DEFAULT_ADDR, vec![reg::I2C_ADDRESS, addr as u8])]);
            let r = c.regs.regs[&addr];
            assert_eq!(r[reg::PAD_VOLTAGE as usize] & 1, 1);
            assert_eq!(r[reg::INTERRUPT_CONFIG as usize], 4);
            assert_eq!(r[reg::SYSRANGE_START as usize], BACK_TO_BACK);
            assert_eq!((r[0x80], r[0xFF]), (0, 0)); // private page closed
        }
    }

    #[test]
    fn a_sensor_missing_at_start_is_named() {
        let sim = SimTof::new(3, 800);
        sim.chips.borrow_mut()[1].dead = true;
        let mut pins = sim.pins();
        pins.lines = vec![17, 27, 22];
        let e = TofArray::open(Box::new(sim.clone()), Box::new(pins)).err().unwrap();
        assert!(e.contains("sensor 1") && e.contains("GPIO 27"), "{e}");
        assert!(open(&SimTof::new(0, 800)).is_err());
        assert!(open(&SimTof::new(MAX_SENSORS + 1, 800)).is_err());
    }

    #[test]
    fn an_unwired_xshut_line_is_found() {
        struct Stuck(SimPins);
        impl Pins for Stuck {
            fn lines(&self) -> &[u32] {
                self.0.lines()
            }
            fn set(&mut self, index: usize, _high: bool) -> Result<(), String> {
                self.0.set(index, true)
            }
        }
        let sim = SimTof::new(1, 800);
        let e = TofArray::open(Box::new(sim.clone()), Box::new(Stuck(sim.pins())));
        assert!(e.err().unwrap().contains("XSHUT wiring"));
    }

    #[test]
    fn one_sensor_is_read_per_poll_and_readings_go_stale() {
        let sim = SimTof::new(3, 800);
        let mut tof = open(&sim).unwrap();
        let t = Instant::now();
        assert!(tof.ranges(t).iter().all(|r| r.is_nan())); // never read
        for k in 0..3 {
            tof.poll(t + ms(20 * k));
            let fresh = tof.ranges(t + ms(20 * k)).iter().filter(|r| **r == 0.8).count();
            assert_eq!(fresh as u64, k + 1);
        }
        // Results stop coming: polls succeed, but the readings age.
        for c in sim.chips.borrow_mut().iter_mut() {
            c.ready = false;
        }
        for _ in 0..3 {
            tof.poll(t + ms(60));
        }
        assert_eq!(tof.ranges(t + ms(200)), [0.8; 3]);
        let r = tof.ranges(t + ms(201));
        assert!(r[0].is_nan() && r[1..] == [0.8; 2], "{r:?}");
        assert!(tof.ranges(t + ms(241)).iter().all(|r| r.is_nan()));
    }

    #[test]
    fn a_dying_sensor_does_not_affect_the_others_and_is_retried() {
        let sim = SimTof::new(3, 800);
        let mut tof = open(&sim).unwrap();
        let mut t = Instant::now();
        let mut turn = |tof: &mut TofArray| {
            for _ in 0..3 {
                t += ms(20);
                tof.poll(t);
            }
            tof.ranges(t)
        };
        assert_eq!(turn(&mut tof), [0.8; 3]);
        sim.chips.borrow_mut()[1].dead = true;
        sim.chips.borrow_mut()[2].mm = 500;
        for _ in 0..20 {
            let r = turn(&mut tof);
            assert!(r[0] == 0.8 && r[1].is_nan() && r[2] == 0.5, "{r:?}");
        }
        sim.chips.borrow_mut()[1].dead = false;
        assert_eq!(turn(&mut tof), [0.8, 0.8, 0.5]);
        // A hardware failure code drops the reading at once.
        sim.chips.borrow_mut()[0].status = 2;
        assert!(turn(&mut tof)[0].is_nan());
    }

    #[test]
    fn status_codes_map_to_metres_nothing_or_no_reading() {
        let code = |c: u8| c << 3;
        assert_eq!(range_m(code(11), 640), Some(0.64));
        assert_eq!(range_m(code(11) | 0x81, 640), Some(0.64)); // other bits ignored
        assert_eq!(range_m(code(11), 1900), Some(MAX_RANGE_M));
        assert_eq!(range_m(code(11), 8190), Some(MAX_RANGE_M));
        for c in [4, 6, 9] {
            assert_eq!(range_m(code(c), 8190), Some(MAX_RANGE_M), "code {c}");
            assert_eq!(range_m(code(c), 300), None, "code {c}: an echo it does not trust");
        }
        for c in [0, 1, 2, 3, 5, 7, 8, 10, 12, 13, 14, 15] {
            assert_eq!(range_m(code(c), 8190), None, "code {c}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn gpio_structs_have_the_kernel_layout() {
        use std::mem::{offset_of, size_of};
        // The ioctl numbers carry the struct size in bits 16-29.
        assert_eq!(size_of::<gpio::LineRequest>(), (gpio::GET_LINE >> 16) as usize & 0x3FFF);
        assert_eq!(
            size_of::<gpio::LineValues>(),
            (gpio::SET_VALUES >> 16) as usize & 0x3FFF
        );
        assert_eq!(offset_of!(gpio::LineRequest, config), 288);
        assert_eq!(offset_of!(gpio::LineRequest, num_lines), 560);
        assert_eq!(offset_of!(gpio::LineRequest, fd), 588);
        let e = LinuxGpio::open("/dev/null", &[17]).err().unwrap();
        assert!(e.contains("/dev/null"), "{e}");
    }
}
