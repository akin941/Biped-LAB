//! Sim bridge wire format: fixed-size little-endian frames over TCP.
//!
//! Must match `bipedlab.runtime_bridge` (Python). The sim is the server and
//! steps in lockstep: it sends `Hello` once, then one `State` per control
//! period and waits for the matching `Action`.
//!
//! ```text
//! Hello  : magic "BPLB" | version u16 | n u16 | n_ranges u16 (version 3 only)
//!          | control_dt f64 | n x (lower, upper, default, kp, torque_limit) f64
//! State  : tag 1 u8 | step u64 | time f64 | quat 4 f64 | gyro 3 f64 | bus_voltage f64
//!          | max_temperature f64 | qpos n f64 | qvel n f64 | ranges n_ranges f64 | estop u8
//! Action : tag 2 u8 | step u64 | torque_enable u8 | fault_bits u32 | targets n f64
//! ```
//!
//! Version 3 adds the range sensors (ADR-0016). A version 2 `Hello` means no
//! ranges, and `HelloFrame::write` still emits it when there are none, so the
//! committed `.hello` files stay valid. The ranges travel beside `Hello` and
//! `State`, not in them: the supervisor and the controllers take a `State`, so
//! they cannot depend on a range sensor.

use std::io::{self, Read, Write};

pub const MAGIC: &[u8; 4] = b"BPLB";
pub const VERSION: u16 = 3;
/// Same frames without range sensors.
pub const VERSION_NO_RANGES: u16 = 2;
/// f64 fields per joint in `Hello`.
const JOINT_FIELDS: usize = 5;
pub const TAG_STATE: u8 = 1;
pub const TAG_ACTION: u8 = 2;
/// Upper bound on joints, so a corrupt header cannot make us allocate much.
pub const MAX_JOINTS: usize = 64;
/// Upper bound on range sensors, for the same reason.
pub const MAX_RANGES: usize = 16;

#[derive(Debug, Clone, PartialEq)]
pub struct JointSpec {
    pub lower: f64,
    pub upper: f64,
    pub default: f64,
    /// Position-servo stiffness (N*m/rad), as the servo firmware is set.
    pub kp: f64,
    /// Servo torque limit (N*m), stall torque at the bus voltage.
    pub torque_limit: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hello {
    pub control_dt: f64,
    pub joints: Vec<JointSpec>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub step: u64,
    pub time: f64,
    pub quat: [f64; 4],
    pub gyro: [f64; 3],
    /// Servo bus voltage (V).
    pub bus_voltage: f64,
    /// Hottest servo (deg C).
    pub max_temperature: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    /// Software stop from the host or gamepad (S-3); the hardware e-stop cuts
    /// motor power on its own and is never seen here.
    pub estop: bool,
}

/// `Hello` as it is on the wire.
#[derive(Debug, Clone, PartialEq)]
pub struct HelloFrame {
    pub hello: Hello,
    /// Range values in every `StateFrame`; 0 for a version 2 frame.
    pub n_ranges: usize,
}

/// `State` as it is on the wire.
#[derive(Debug, Clone, PartialEq)]
pub struct StateFrame {
    pub state: State,
    /// Range sensors (m), index 0 = right-hand; NaN = no fresh reading (ADR-0016).
    pub ranges: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Action {
    pub step: u64,
    pub torque_enable: bool,
    pub fault_bits: u32,
    pub targets: Vec<f64>,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16(r: &mut impl Read) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f64s(r: &mut impl Read, n: usize) -> io::Result<Vec<f64>> {
    let mut buf = vec![0u8; 8 * n];
    r.read_exact(&mut buf)?;
    Ok(buf
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8-byte chunk")))
        .collect())
}

impl HelloFrame {
    pub fn read(r: &mut impl Read) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(bad("bad magic"));
        }
        let version = read_u16(r)?;
        if version != VERSION && version != VERSION_NO_RANGES {
            return Err(bad("unsupported protocol version"));
        }
        let n = read_u16(r)? as usize;
        if n == 0 || n > MAX_JOINTS {
            return Err(bad("joint count out of range"));
        }
        let n_ranges = if version == VERSION { read_u16(r)? as usize } else { 0 };
        if n_ranges > MAX_RANGES {
            return Err(bad("range sensor count out of range"));
        }
        let control_dt = read_f64s(r, 1)?[0];
        if !(control_dt.is_finite() && control_dt > 0.0 && control_dt < 1.0) {
            return Err(bad("control_dt out of range"));
        }
        let v = read_f64s(r, JOINT_FIELDS * n)?;
        let joints = v
            .chunks_exact(JOINT_FIELDS)
            .map(|c| JointSpec {
                lower: c[0],
                upper: c[1],
                default: c[2],
                kp: c[3],
                torque_limit: c[4],
            })
            .collect::<Vec<_>>();
        for j in &joints {
            let ok = [j.lower, j.upper, j.default, j.kp, j.torque_limit]
                .iter()
                .all(|v| v.is_finite());
            if !ok
                || j.lower >= j.upper
                || j.default < j.lower
                || j.default > j.upper
                || j.kp <= 0.0
                || j.torque_limit <= 0.0
            {
                return Err(bad("invalid joint range"));
            }
        }
        Ok(HelloFrame {
            hello: Hello { control_dt, joints },
            n_ranges,
        })
    }

    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        let h = &self.hello;
        let version = if self.n_ranges == 0 { VERSION_NO_RANGES } else { VERSION };
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(h.joints.len() as u16).to_le_bytes());
        if self.n_ranges > 0 {
            out.extend_from_slice(&(self.n_ranges as u16).to_le_bytes());
        }
        out.extend_from_slice(&h.control_dt.to_le_bytes());
        for j in &h.joints {
            for v in [j.lower, j.upper, j.default, j.kp, j.torque_limit] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        w.write_all(&out)
    }
}

impl StateFrame {
    pub fn read(r: &mut impl Read, n: usize, n_ranges: usize) -> io::Result<Self> {
        if read_u8(r)? != TAG_STATE {
            return Err(bad("expected a state frame"));
        }
        let step = read_u64(r)?;
        let v = read_f64s(r, 1 + 4 + 3 + 2 + 2 * n + n_ranges)?;
        let estop = read_u8(r)? != 0;
        Ok(StateFrame {
            state: State {
                step,
                time: v[0],
                quat: [v[1], v[2], v[3], v[4]],
                gyro: [v[5], v[6], v[7]],
                bus_voltage: v[8],
                max_temperature: v[9],
                qpos: v[10..10 + n].to_vec(),
                qvel: v[10 + n..10 + 2 * n].to_vec(),
                estop,
            },
            ranges: v[10 + 2 * n..].to_vec(),
        })
    }

    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        let s = &self.state;
        let mut out = vec![TAG_STATE];
        out.extend_from_slice(&s.step.to_le_bytes());
        let power = [s.bus_voltage, s.max_temperature];
        for v in std::iter::once(&s.time)
            .chain(&s.quat)
            .chain(&s.gyro)
            .chain(&power)
            .chain(&s.qpos)
            .chain(&s.qvel)
            .chain(&self.ranges)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(u8::from(s.estop));
        w.write_all(&out)
    }
}

impl Action {
    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        let mut out = vec![TAG_ACTION];
        out.extend_from_slice(&self.step.to_le_bytes());
        out.push(u8::from(self.torque_enable));
        out.extend_from_slice(&self.fault_bits.to_le_bytes());
        for v in &self.targets {
            out.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&out)
    }

    pub fn read(r: &mut impl Read, n: usize) -> io::Result<Self> {
        if read_u8(r)? != TAG_ACTION {
            return Err(bad("expected an action frame"));
        }
        let step = read_u64(r)?;
        let torque_enable = read_u8(r)? != 0;
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(Action {
            step,
            torque_enable,
            fault_bits: u32::from_le_bytes(b),
            targets: read_f64s(r, n)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hello() -> Hello {
        Hello {
            control_dt: 0.02,
            joints: vec![
                JointSpec {
                    lower: -1.0,
                    upper: 1.0,
                    default: 0.0,
                    kp: 5.0,
                    torque_limit: 0.52,
                },
                JointSpec {
                    lower: -0.1,
                    upper: 2.2,
                    default: 0.6,
                    kp: 5.0,
                    torque_limit: 0.52,
                },
            ],
        }
    }

    fn hello_frame(n_ranges: usize) -> HelloFrame {
        HelloFrame {
            hello: hello(),
            n_ranges,
        }
    }

    #[test]
    fn frames_round_trip() {
        // Version 2 (no ranges) and version 3; the ranges sit between qvel and estop.
        for (version, ranges) in [(2u8, vec![]), (3, vec![0.4, 1.2, 0.7])] {
            let (n, len) = (ranges.len(), if ranges.is_empty() { 0 } else { 2 });
            let mut buf = Vec::new();
            hello_frame(n).write(&mut buf).unwrap();
            assert_eq!(buf.len(), 4 + 2 + 2 + len + 8 + 2 * 40);
            assert_eq!(buf[4..6], [version, 0]);
            assert_eq!(HelloFrame::read(&mut buf.as_slice()).unwrap(), hello_frame(n));

            let s = StateFrame {
                state: state(),
                ranges: ranges.clone(),
            };
            let mut buf = Vec::new();
            s.write(&mut buf).unwrap();
            assert_eq!(buf.len(), 1 + 8 + 8 * (10 + 4 + n) + 1);
            for (k, r) in ranges.iter().enumerate() {
                assert_eq!(buf[121 + 8 * k..129 + 8 * k], r.to_le_bytes());
            }
            assert_eq!(StateFrame::read(&mut buf.as_slice(), 2, n).unwrap(), s);
        }

        let a = Action {
            step: 7,
            torque_enable: true,
            fault_bits: 5,
            targets: vec![0.1, 0.2],
        };
        let mut buf = Vec::new();
        a.write(&mut buf).unwrap();
        assert_eq!(buf.len(), 1 + 8 + 1 + 4 + 16);
        assert_eq!(Action::read(&mut buf.as_slice(), 2).unwrap(), a);
    }

    #[test]
    fn a_missing_range_survives_the_wire() {
        let s = StateFrame {
            state: state(),
            ranges: vec![f64::NAN, 0.5],
        };
        let mut buf = Vec::new();
        s.write(&mut buf).unwrap();
        let got = StateFrame::read(&mut buf.as_slice(), 2, 2).unwrap();
        assert!(got.ranges[0].is_nan() && got.ranges[1] == 0.5);
    }

    #[test]
    fn the_committed_hello_files_are_unchanged_by_a_round_trip() {
        for file in [
            &include_bytes!("../../hardware/calibration/biped_ds3218.hello")[..],
            &include_bytes!("../../hardware/calibration/biped_v1_sts3215.hello")[..],
        ] {
            let f = HelloFrame::read(&mut &file[..]).unwrap();
            assert_eq!((f.n_ranges, f.hello.joints.len()), (0, 10));
            let mut buf = Vec::new();
            f.write(&mut buf).unwrap();
            assert_eq!(buf, file);
        }
    }

    fn state() -> State {
        State {
            step: 7,
            time: 0.14,
            quat: [1.0, 0.0, 0.0, 0.0],
            gyro: [0.1, -0.2, 0.3],
            bus_voltage: 7.4,
            max_temperature: 35.0,
            qpos: vec![0.5, 0.6],
            qvel: vec![-1.0, 1.0],
            estop: false,
        }
    }

    #[test]
    fn rejects_bad_headers() {
        let mut buf = Vec::new();
        hello_frame(0).write(&mut buf).unwrap();
        let mut wrong = buf.clone();
        wrong[0] = b'X';
        assert!(HelloFrame::read(&mut wrong.as_slice()).is_err());
        let mut many = buf.clone();
        many[6..8].copy_from_slice(&(MAX_JOINTS as u16 + 1).to_le_bytes());
        assert!(HelloFrame::read(&mut many.as_slice()).is_err());
        let mut newer = buf.clone();
        newer[4] = 4;
        assert!(HelloFrame::read(&mut newer.as_slice()).is_err());
        for (n, ok) in [(MAX_RANGES, true), (MAX_RANGES + 1, false)] {
            let mut ranges = Vec::new();
            hello_frame(n).write(&mut ranges).unwrap();
            assert_eq!(HelloFrame::read(&mut ranges.as_slice()).is_ok(), ok);
        }
        let mut inverted = Vec::new();
        let mut f = hello_frame(0);
        (f.hello.joints[0].lower, f.hello.joints[0].upper) = (1.0, -1.0);
        f.write(&mut inverted).unwrap();
        assert!(HelloFrame::read(&mut inverted.as_slice()).is_err());
        // Truncated frame.
        assert!(HelloFrame::read(&mut &buf[..buf.len() - 1]).is_err());
    }
}
