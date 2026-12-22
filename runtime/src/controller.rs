//! Controllers turn (state, gated command) into joint targets.
//!
//! `Stand` holds the stand pose; the learned policy (`policy::Policy`, WP4-10)
//! implements the same trait. The fault-injection controllers exist only to
//! exercise the safety supervisor in the sim tests.

use crate::gate::Command;
use crate::protocol::{Hello, State};

pub trait Controller {
    fn targets(&mut self, state: &State, cmd: Command) -> Vec<f64>;

    /// The targets that actually went out this period, after the safety
    /// supervisor. A controller that observes its own commands (PWM servos
    /// without feedback, G4.5) keeps them; the default ignores them.
    fn sent(&mut self, _targets: &[f64]) {}

    /// Called before `targets`: true while a command channel is open and no
    /// client has commanded the robot yet.
    fn waiting(&mut self, _for_client: bool) {}
}

/// Holds the default (stand) pose sent by the sim.
pub struct Stand {
    pose: Vec<f64>,
}

impl Stand {
    pub fn new(hello: &Hello) -> Self {
        Stand {
            pose: hello.joints.iter().map(|j| j.default).collect(),
        }
    }
}

impl Controller for Stand {
    fn targets(&mut self, _state: &State, _cmd: Command) -> Vec<f64> {
        self.pose.clone()
    }
}

/// Sits down from the stand pose (WP5-19): from time `at` the pitch joints
/// follow a smoothstep over `seconds` to a crouch with knee bend `knee`
/// (trunk upright, feet flat: hip pitch and ankle take −knee/2 each), then
/// hold it. In sim (`scripts/sit_stand.py`) knee 2.0 over 1 s stays upright
/// at a third of the servo torque and lowers the trunk before torque-off.
/// Opt-in only: the shutdown and fault paths still cut torque at once.
pub struct Sit {
    stand: Vec<f64>,
    sit: Vec<f64>,
    at: f64,
    seconds: f64,
}

/// Leg joint order: hip yaw, hip roll, hip pitch, knee, ankle pitch.
const PITCH: [(usize, f64); 3] = [(2, -0.5), (3, 1.0), (4, -0.5)];

impl Sit {
    pub fn new(hello: &Hello, at: f64, seconds: f64, knee: f64) -> Result<Self, String> {
        if hello.joints.len() % 5 != 0 || hello.joints.is_empty() {
            return Err(format!("sit needs 5 joints per leg, got {}", hello.joints.len()));
        }
        if !(at >= 0.0 && seconds > 0.0 && knee.is_finite()) {
            return Err("sit: AT >= 0, SECONDS > 0, finite KNEE".into());
        }
        let stand: Vec<f64> = hello.joints.iter().map(|j| j.default).collect();
        let mut sit = stand.clone();
        for leg in 0..hello.joints.len() / 5 {
            for (k, share) in PITCH {
                let j = &hello.joints[5 * leg + k];
                let q = share * knee;
                if q < j.lower || q > j.upper {
                    return Err(format!(
                        "sit: knee {knee} needs joint {} at {q:.3}, outside {}..{}",
                        5 * leg + k,
                        j.lower,
                        j.upper
                    ));
                }
                sit[5 * leg + k] = q;
            }
        }
        Ok(Sit {
            stand,
            sit,
            at,
            seconds,
        })
    }
}

impl Controller for Sit {
    fn targets(&mut self, state: &State, _cmd: Command) -> Vec<f64> {
        let x = ((state.time - self.at) / self.seconds).clamp(0.0, 1.0);
        let s = x * x * (3.0 - 2.0 * x);
        self.stand.iter().zip(&self.sit).map(|(a, b)| a + (b - a) * s).collect()
    }
}

/// Stands still when told to stop (WP6-13). The walking policy keeps stepping
/// on a zero command (MAC-64: 20 deg net turn, up to 38 deg/s), so the gyro
/// never sees a quiet robot and odometry cannot re-measure its bias. After the
/// gated command has been zero for `after` s, the targets blend (smoothstep over
/// `blend` s) from the inner controller's to the stand pose and hold it; once a
/// non-zero command arrives they blend back. The inner controller runs every
/// period (its history stays current) and sees, through `sent`, what went out.
/// Before the first non-zero command it holds only while no client commands the
/// robot (`waiting`, also after `after` s): a client can come minutes later, and
/// the stepping policy turns ~7 deg/s meanwhile (MAC-71). With a client it lets
/// go, so the policy starts the first walk from its own settle (MAC-68: walking
/// off out of the hold changed the doorway's first turn).
/// Opt-in (`--hold-still AFTER:BLEND`); it only chooses targets, the safety
/// supervisor still filters them.
pub struct HoldStill {
    inner: Box<dyn Controller>,
    stand: Vec<f64>,
    after: f64,
    blend: f64,
    zero_since: Option<f64>,
    /// 0 = the inner controller's targets, 1 = the stand pose.
    w: f64,
    last_time: Option<f64>,
    walked: bool,
    waiting: bool,
}

impl HoldStill {
    pub fn new(inner: Box<dyn Controller>, hello: &Hello, after: f64, blend: f64) -> Result<Self, String> {
        if !(after >= 0.0 && blend > 0.0 && after.is_finite() && blend.is_finite()) {
            return Err("hold-still: AFTER >= 0, BLEND > 0".into());
        }
        Ok(HoldStill {
            inner,
            stand: hello.joints.iter().map(|j| j.default).collect(),
            after,
            blend,
            zero_since: None,
            w: 0.0,
            last_time: None,
            walked: false,
            waiting: false,
        })
    }

    /// Weight of the stand pose in the last targets (0..1).
    pub fn weight(&self) -> f64 {
        self.w
    }
}

fn is_zero(cmd: Command) -> bool {
    cmd.vx.abs() < 1e-3 && cmd.vy.abs() < 1e-3 && cmd.wz.abs() < 1e-3
}

impl Controller for HoldStill {
    fn waiting(&mut self, for_client: bool) {
        self.waiting = for_client;
        self.inner.waiting(for_client);
    }

    fn targets(&mut self, state: &State, cmd: Command) -> Vec<f64> {
        let inner = self.inner.targets(state, cmd);
        let dt = self.last_time.map_or(0.0, |t| (state.time - t).max(0.0));
        self.last_time = Some(state.time);
        let hold = if !self.walked && !self.waiting && is_zero(cmd) {
            self.zero_since = None;
            false
        } else if is_zero(cmd) {
            let since = *self.zero_since.get_or_insert(state.time);
            state.time - since >= self.after
        } else {
            self.walked = true;
            self.zero_since = None;
            false
        };
        // `w` moves linearly in time; the smoothstep of it shapes the blend.
        let step = dt / self.blend;
        self.w = if hold {
            (self.w + step).min(1.0)
        } else {
            (self.w - step).max(0.0)
        };
        let s = self.w * self.w * (3.0 - 2.0 * self.w);
        inner.iter().zip(&self.stand).map(|(a, b)| a + (b - a) * s).collect()
    }

    fn sent(&mut self, targets: &[f64]) {
        self.inner.sent(targets);
    }
}

/// Fault injection: from time `at` on, wraps another controller's output.
pub enum Injected {
    /// Every target becomes NaN.
    NonFinite,
    /// Joint `joint` target jumps by `delta` rad.
    Jump { joint: usize, delta: f64 },
}

pub struct FaultInjector<C: Controller> {
    pub inner: C,
    pub at: f64,
    pub fault: Injected,
}

impl<C: Controller> Controller for FaultInjector<C> {
    fn waiting(&mut self, for_client: bool) {
        self.inner.waiting(for_client);
    }

    fn targets(&mut self, state: &State, cmd: Command) -> Vec<f64> {
        let mut t = self.inner.targets(state, cmd);
        if state.time >= self.at {
            match self.fault {
                Injected::NonFinite => t.iter_mut().for_each(|v| *v = f64::NAN),
                Injected::Jump { joint, delta } => {
                    if let Some(v) = t.get_mut(joint) {
                        *v += delta;
                    }
                }
            }
        }
        t
    }

    fn sent(&mut self, targets: &[f64]) {
        self.inner.sent(targets);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::JointSpec;

    fn hello() -> Hello {
        Hello {
            control_dt: 0.02,
            joints: (0..2)
                .map(|j| JointSpec {
                    lower: -1.0,
                    upper: 1.0,
                    default: 0.1 * j as f64,
                    kp: 2.0,
                    torque_limit: 1.0,
                })
                .collect(),
        }
    }

    fn state(time: f64) -> State {
        State {
            step: 1,
            time,
            quat: [1.0, 0.0, 0.0, 0.0],
            gyro: [0.0; 3],
            bus_voltage: 7.4,
            max_temperature: 35.0,
            qpos: vec![0.0; 2],
            qvel: vec![0.0; 2],
            estop: false,
        }
    }

    /// Always asks for 0.5 rad on every joint (a "walking" controller).
    struct Walker;
    impl Controller for Walker {
        fn targets(&mut self, _state: &State, _cmd: Command) -> Vec<f64> {
            vec![0.5, 0.5]
        }
    }

    const GO: Command = Command {
        vx: 0.2,
        vy: 0.0,
        wz: 0.0,
    };
    const ZERO: Command = Command {
        vx: 0.0,
        vy: 0.0,
        wz: 0.0,
    };

    #[test]
    fn hold_still_blends_to_stand_after_a_zero_command_and_back() {
        let h = hello();
        let mut c = HoldStill::new(Box::new(Walker), &h, 1.0, 0.5).unwrap();
        let mut t = 0.0;
        let mut run = |c: &mut HoldStill, cmd: Command, secs: f64| {
            let mut out = Vec::new();
            let end = t + secs;
            while t < end - 1e-9 {
                out = c.targets(&state(t), cmd);
                t += 0.02;
            }
            out
        };
        assert_eq!(run(&mut c, GO, 1.0), vec![0.5, 0.5]);
        assert_eq!(run(&mut c, ZERO, 0.9), vec![0.5, 0.5]); // still walking: < AFTER
        let mid = run(&mut c, ZERO, 0.35);
        assert!(mid[0] < 0.5 && mid[0] > 0.0, "{mid:?}");
        let held = run(&mut c, ZERO, 1.0);
        assert!(
            (held[0] - 0.0).abs() < 1e-12 && (held[1] - 0.1).abs() < 1e-12,
            "{held:?}"
        );
        assert_eq!(c.weight(), 1.0);
        let back = run(&mut c, GO, 0.1);
        assert!(back[0] > 0.0 && back[0] < 0.5, "{back:?}"); // blends, no jump
        assert_eq!(run(&mut c, GO, 1.0), vec![0.5, 0.5]);
    }

    #[test]
    fn hold_still_never_moves_a_target_faster_than_the_blend() {
        let h = hello();
        let mut c = HoldStill::new(Box::new(Walker), &h, 0.0, 0.5).unwrap();
        let mut prev = 0.5;
        for k in 0..100 {
            let cmd = if (k / 20) % 2 == 0 { ZERO } else { GO };
            let v = c.targets(&state(0.02 * k as f64), cmd)[0];
            // smoothstep slope <= 1.5 / BLEND, times the 0.5 rad span, per 0.02 s
            assert!(
                (v - prev).abs() <= 1.5 / 0.5 * 0.5 * 0.02 + 1e-12,
                "k {k}: {prev} -> {v}"
            );
            prev = v;
        }
    }

    #[test]
    fn hold_still_waits_for_the_first_walk() {
        let h = hello();
        let mut c = HoldStill::new(Box::new(Walker), &h, 0.5, 0.5).unwrap();
        for k in 0..150 {
            assert_eq!(c.targets(&state(0.02 * k as f64), ZERO), vec![0.5, 0.5]);
        }
        c.targets(&state(3.0), GO);
        let mut last = vec![];
        for k in 1..100 {
            last = c.targets(&state(3.0 + 0.02 * k as f64), ZERO);
        }
        assert!((last[0] - 0.0).abs() < 1e-12, "{last:?}");
    }

    #[test]
    fn hold_still_stands_until_a_client_comes() {
        let h = hello();
        let mut c = HoldStill::new(Box::new(Walker), &h, 0.5, 0.5).unwrap();
        let run = |c: &mut HoldStill, waiting: bool, k: std::ops::Range<u32>| {
            let mut out = vec![];
            for k in k {
                c.waiting(waiting);
                out = c.targets(&state(0.02 * k as f64), ZERO);
            }
            out
        };
        // A client within AFTER (the simulator's own planner): never a hold.
        assert_eq!(run(&mut c, true, 0..20), vec![0.5, 0.5]);
        assert_eq!(run(&mut c, false, 20..150), vec![0.5, 0.5]);
        // Nobody for longer: stands. A client comes: the inner controller again.
        let mut c = HoldStill::new(Box::new(Walker), &h, 0.5, 0.5).unwrap();
        let held = run(&mut c, true, 0..500);
        assert!((held[0] - 0.0).abs() < 1e-12 && (held[1] - 0.1).abs() < 1e-12);
        let back = run(&mut c, false, 500..505);
        assert!(back[0] > 0.0 && back[0] < 0.5, "{back:?}"); // blends, no jump
        assert_eq!(run(&mut c, false, 505..560), vec![0.5, 0.5]);
    }

    #[test]
    fn hold_still_rejects_bad_times() {
        let h = hello();
        assert!(HoldStill::new(Box::new(Walker), &h, -1.0, 0.5).is_err());
        assert!(HoldStill::new(Box::new(Walker), &h, 1.0, 0.0).is_err());
    }
}
