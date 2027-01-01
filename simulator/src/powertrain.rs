//! The longitudinal dynamics of a CARLA UE5 vehicle (Chaos vehicle
//! physics), reduced to what moves a body along its heading: engine torque
//! curve, automatic gearbox, engine braking, wheel brakes, the tyres' grip
//! limit, the body's linear damping and aerodynamic drag.
//!
//! The equations are Chaos's (`FSimpleEngineSim`, `FSimpleTransmissionSim`,
//! `UChaosWheeledVehicleSimulation::ApplyInput` and
//! `ProcessMechanicalSimulation`, `FSimpleWheelSim::Simulate`,
//! `FSimpleAerodynamicsSim`); the parameters are each blueprint's
//! `VehiclePhysicsControl` on CARLA 1.0 (`data/carla-1.0-blueprints.json`).
//! Fitted to CARLA 1.0's step responses (throttle, coasting, braking) of
//! `vehicle.mini.cooper`, `vehicle.kia.niro`, `vehicle.kawasaki.ninja` and
//! `vehicle.gazelle.omafiets`: within 1-3 km/h RMS.

use serde_json::Value as Json;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

const GRAVITY: f32 = 9.81;
const AIR_DENSITY: f32 = 1.225;
/// The tyres' surface friction: grip = load x this x the wheel's friction
/// multiplier (fitted: the braking deceleration two-wheelers saturate at).
const SURFACE_FRICTION: f32 = 0.45;
/// The body's linear damping (1/s), UE's default for a rigid body.
const LINEAR_DAMPING: f32 = 0.01;
/// A vehicle at rest pulls away only once its drive force exceeds this
/// much acceleration (m/s^2): CARLA's cars do not creep off at throttle 0.2.
const BREAKAWAY: f32 = 0.3;
/// Chaos's engine speed follows the wheels' at this rate (1/s).
const ENGINE_FOLLOW: f32 = 4.0;
/// `FVehicleEngineConfig::FillEngineSetup` samples the torque curve in
/// steps of `MaxRPM / 20` (its `NumSamples`).
const TORQUE_CURVE_STEPS: f32 = 20.0;

/// `data/carla-1.0-blueprints.json` (`tools/carla_blueprints.py`): CARLA
/// 1.0's vehicles (physics control, box) and pedestrians (box).
pub fn carla_blueprints() -> &'static Json {
    static DATA: OnceLock<Json> = OnceLock::new();
    DATA.get_or_init(|| {
        serde_json::from_str(include_str!("../data/carla-1.0-blueprints.json"))
            .expect("data/carla-1.0-blueprints.json")
    })
}

/// A blueprint's powertrain and brakes, from its CARLA physics control.
#[derive(Clone, Debug)]
pub struct Powertrain {
    pub mass: f32,
    max_torque: f32,
    max_rpm: f32,
    idle_rpm: f32,
    /// The torque curve as Chaos's engine holds it (`FNormalisedGraph`): the
    /// physics control's curve sampled from 0 rpm in steps of `max_rpm` /
    /// [`TORQUE_CURVE_STEPS`], each sample divided by the curve's largest key.
    torque_graph: Vec<f32>,
    /// `max_rpm` and `idle_rpm` as the engine's setup stores them: Chaos's
    /// `FSimpleEngineConfig` keeps both as `uint16`, and its torque lookup
    /// reads those.
    engine_max_rpm: f32,
    engine_idle_rpm: f32,
    gears: Vec<f32>,
    reverse: f32,
    final_ratio: f32,
    efficiency: f32,
    change_up_rpm: f32,
    change_down_rpm: f32,
    gear_change_time: f32,
    engine_brake: f32,
    /// 0.5 x drag coefficient x frontal area (m^2).
    drag: f32,
    pub wheel_radius: f32,
    engine_wheels: f32,
    brake_torque: f32,
    handbrake_torque: f32,
    grip: f32,
    /// Front wheels' maximum steering angle (degrees).
    pub max_steer_deg: f32,
    /// Front-to-rear axle distance (m).
    pub wheelbase: f32,
    /// From the actor's origin back to the rear axle (m).
    pub rear_axle: f32,
    /// Steering authority by speed: (km/h, fraction of the maximum angle).
    pub steering_curve: Vec<(f32, f32)>,
}

/// What changes as a vehicle drives: gear and engine speed.
#[derive(Clone, Debug, Default)]
pub struct DriveState {
    /// Current gear: 0 neutral (and while changing), -1 reverse.
    pub gear: i32,
    target_gear: i32,
    shift_left: f32,
    pub rpm: f32,
}

fn f(v: &Json, k: &str) -> Option<f32> {
    v.get(k)?.as_f64().map(|x| x as f32)
}

fn pairs(v: &Json, k: &str) -> Vec<(f32, f32)> {
    v.get(k)
        .and_then(Json::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|p| Some((f(p, "x")?, f(p, "y")?)))
                .collect()
        })
        .unwrap_or_default()
}

/// UE's `FRichCurve::Eval` over linear keys (those CARLA's physics control
/// adds), searching them in the order they are stored, as UE does: a lower
/// bound by time, clamped to the first and last key's value outside them.
fn eval_curve(keys: &[(f32, f32)], x: f32) -> f32 {
    match keys {
        [] => 0.0,
        [only] => only.1,
        [first, ..] if x < first.0 => first.1,
        [.., last] if x > last.0 => last.1,
        _ => {
            let (mut first, mut count) = (1, keys.len() - 2);
            while count > 0 {
                let step = count / 2;
                let middle = first + step;
                if x >= keys[middle].0 {
                    first = middle + 1;
                    count -= step + 1;
                } else {
                    count = step;
                }
            }
            let ((t0, v0), (t1, v1)) = (keys[first - 1], keys[first]);
            if t1 - t0 > 0.0 {
                v0 + (v1 - v0) * ((x - t0) / (t1 - t0))
            } else {
                v0
            }
        }
    }
}

/// The torque curve as `FVehicleEngineConfig::FillEngineSetup` hands it to
/// Chaos's engine: from 0, in float steps of `max_rpm / 20` while at most
/// `max_rpm` (21 samples, or 20 where the float sum passes `max_rpm`), each
/// the curve there over its largest key (`FRichCurve::GetValueRange`).
fn sample_torque_curve(keys: &[(f32, f32)], max_rpm: f32, peak: f32) -> Vec<f32> {
    let step = max_rpm / TORQUE_CURVE_STEPS;
    let mut graph = Vec::new();
    if step > 0.0 && step.is_finite() {
        let mut x = 0.0f32;
        while x <= max_rpm {
            graph.push(eval_curve(keys, x) / peak);
            x += step;
        }
    }
    graph
}

fn floats(v: &Json, k: &str) -> Vec<f32> {
    v.get(k)
        .and_then(Json::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_f64().map(|x| x as f32))
                .collect()
        })
        .unwrap_or_default()
}

impl Powertrain {
    /// The engine's top speed (rpm).
    pub fn max_rpm(&self) -> f32 {
        self.max_rpm
    }

    /// From one vehicle's entry of `data/carla-1.0-blueprints.json`.
    pub fn from_json(v: &Json) -> Option<Powertrain> {
        let wheels = v.get("wheels")?.as_array()?;
        if wheels.is_empty() {
            return None;
        }
        let curve = pairs(v, "torque_curve");
        let peak = curve.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
        if peak <= 0.0 {
            return None;
        }
        let max_rpm = f(v, "max_rpm")?;
        let idle_rpm = f(v, "idle_rpm").unwrap_or(750.0);
        // Chaos's differential: 1 all-wheel, 2 front-wheel, 3 rear-wheel drive.
        let diff = v
            .get("differential_type")
            .and_then(Json::as_i64)
            .unwrap_or(1);
        let axle = |w: &Json| w.get("axle_type").and_then(Json::as_i64).unwrap_or(0);
        let driven = |w: &Json| match diff {
            2 => axle(w) == 1,
            3 => axle(w) == 2,
            _ => true,
        };
        let sum = |k: &str, pred: &dyn Fn(&Json) -> bool| -> f32 {
            wheels
                .iter()
                .filter(|w| pred(w))
                .filter_map(|w| f(w, k))
                .sum()
        };
        let is_true =
            |k: &'static str| move |w: &Json| w.get(k).and_then(Json::as_bool).unwrap_or(false);
        let front_x: Vec<f32> = wheels
            .iter()
            .filter(|w| axle(w) == 1)
            .filter_map(|w| w.get("offset_x").and_then(Json::as_f64).map(|x| x as f32))
            .collect();
        let rear_x: Vec<f32> = wheels
            .iter()
            .filter(|w| axle(w) == 2)
            .filter_map(|w| w.get("offset_x").and_then(Json::as_f64).map(|x| x as f32))
            .collect();
        let mean = |x: &[f32]| x.iter().sum::<f32>() / x.len().max(1) as f32;
        Some(Powertrain {
            mass: f(v, "mass")?,
            max_torque: f(v, "max_torque")?,
            max_rpm,
            idle_rpm,
            torque_graph: sample_torque_curve(&curve, max_rpm, peak),
            // The float to uint16 conversion truncates (Rust's `as` also
            // saturates, where C++ leaves it undefined).
            engine_max_rpm: f32::from(max_rpm as u16),
            engine_idle_rpm: f32::from(idle_rpm as u16),
            gears: floats(v, "forward_gear_ratios"),
            reverse: floats(v, "reverse_gear_ratios")
                .first()
                .copied()
                .unwrap_or(3.0),
            final_ratio: f(v, "final_ratio").unwrap_or(1.0),
            efficiency: f(v, "transmission_efficiency").unwrap_or(0.9),
            change_up_rpm: f(v, "change_up_rpm").unwrap_or(4500.0),
            change_down_rpm: f(v, "change_down_rpm").unwrap_or(2000.0),
            gear_change_time: f(v, "gear_change_time").unwrap_or(0.1),
            engine_brake: f(v, "brake_effect").unwrap_or(0.05),
            // chassis_width x chassis_height are in cm.
            drag: 0.5
                * f(v, "drag_coefficient").unwrap_or(0.3)
                * f(v, "chassis_width").unwrap_or(180.0)
                * f(v, "chassis_height").unwrap_or(150.0)
                * 1e-4,
            wheel_radius: f(&wheels[0], "wheel_radius").unwrap_or(35.0) / 100.0,
            engine_wheels: wheels.iter().filter(|w| driven(w)).count() as f32,
            brake_torque: sum("max_brake_torque", &is_true("affected_by_brake")),
            handbrake_torque: sum("max_hand_brake_torque", &is_true("affected_by_handbrake")),
            grip: wheels
                .iter()
                .filter_map(|w| f(w, "friction_force_multiplier"))
                .fold(f32::INFINITY, f32::min),
            max_steer_deg: wheels
                .iter()
                .filter_map(|w| f(w, "max_steer_angle"))
                .fold(0.0f32, f32::max),
            wheelbase: if front_x.is_empty() || rear_x.is_empty() {
                0.0
            } else {
                (mean(&front_x) - mean(&rear_x)).abs()
            },
            rear_axle: if rear_x.is_empty() {
                0.0
            } else {
                -mean(&rear_x)
            },
            steering_curve: pairs(v, "steering_curve"),
        })
    }

    /// The blueprint's powertrain on CARLA 1.0, if it has one there.
    pub fn of(blueprint: &str) -> Option<Arc<Powertrain>> {
        static TABLE: OnceLock<HashMap<String, Arc<Powertrain>>> = OnceLock::new();
        TABLE
            .get_or_init(|| {
                carla_blueprints()["vehicles"]
                    .as_object()
                    .map(|m| {
                        m.iter()
                            .filter_map(|(k, v)| {
                                Some((k.clone(), Arc::new(Powertrain::from_json(v)?)))
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            })
            .get(blueprint)
            .cloned()
    }

    /// Engine torque at `rpm` with the throttle wide open (N m), as
    /// `FSimpleEngineSim::GetTorqueFromRPM` reads it: none within 1 rpm of
    /// the top, otherwise the rpm held to the idle and top speeds and the
    /// sampled curve (`FNormalisedGraph::GetValue`) read in steps of the top
    /// speed over one less than its samples, linearly between them.
    fn torque(&self, rpm: f32) -> f32 {
        let max_rpm = self.engine_max_rpm;
        let g = &self.torque_graph;
        if (rpm - max_rpm).abs() < 1.0 || max_rpm == 0.0 || g.len() < 2 {
            return 0.0;
        }
        let rpm = rpm.clamp(self.engine_idle_rpm.min(max_rpm), max_rpm);
        let step = max_rpm / (g.len() - 1) as f32;
        // C++'s float to int conversion truncates.
        let index = (rpm / step) as usize;
        let ramp = (rpm - index as f32 * step) / step;
        let y = if index >= g.len() - 1 {
            g[g.len() - 1]
        } else {
            g[index] * (1.0 - ramp) + g[index + 1] * ramp
        };
        y * self.max_torque
    }

    fn ratio(&self, gear: i32) -> f32 {
        match gear {
            g if g > 0 => self.gears[(g as usize - 1).min(self.gears.len() - 1)] * self.final_ratio,
            g if g < 0 => -self.reverse * self.final_ratio,
            _ => 0.0,
        }
    }

    fn wheel_rpm(&self, speed: f32) -> f32 {
        speed.abs() / self.wheel_radius * 60.0 / std::f32::consts::TAU
    }

    /// The steering authority at `kmh`, as CARLA's steering curve gives it.
    pub fn steer_authority(&self, kmh: f32) -> f32 {
        let c = &self.steering_curve;
        if c.is_empty() {
            return 1.0;
        }
        if kmh <= c[0].0 {
            return c[0].1;
        }
        for w in c.windows(2) {
            if kmh <= w[1].0 && w[1].0 > w[0].0 {
                return w[0].1 + (w[1].1 - w[0].1) * (kmh - w[0].0) / (w[1].0 - w[0].0);
            }
        }
        c[c.len() - 1].1
    }

    /// A drive state for a vehicle moving at `speed` (m/s): the gear the
    /// automatic gearbox would be in, the engine at the wheels' speed.
    pub fn state_at(&self, speed: f32) -> DriveState {
        let mut s = DriveState {
            gear: if speed > 0.0 { 1 } else { 0 },
            ..DriveState::default()
        };
        if speed > 0.0 && self.change_up_rpm < self.max_rpm {
            while (s.gear as usize) < self.gears.len()
                && self.wheel_rpm(speed) * self.ratio(s.gear) >= self.change_up_rpm
            {
                s.gear += 1;
            }
        }
        s.target_gear = s.gear;
        s.rpm = (self.wheel_rpm(speed) * self.ratio(s.gear).abs()).max(self.idle_rpm);
        s
    }

    /// The longitudinal acceleration (m/s^2, along the heading) of a vehicle
    /// of `mass` (kg; the blueprint's unless a physics control changed it)
    /// moving at `speed` (m/s, negative backwards), and the drive state one
    /// step `dt` on. `g_slope` is gravity along the heading (m/s^2,
    /// positive uphill).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        s: &mut DriveState,
        mass: f32,
        speed: f32,
        throttle: f32,
        brake: f32,
        hand_brake: f32,
        reverse: bool,
        g_slope: f32,
        dt: f32,
    ) -> f32 {
        let throttle = throttle.clamp(0.0, 1.0);
        let brake = brake.clamp(0.0, 1.0);
        // The automatic gearbox: into first (or reverse) when driven off.
        let want = if reverse { -1 } else { 1 };
        if throttle > 0.0 && (s.target_gear == 0 || s.target_gear.signum() != want) {
            s.gear = want;
            s.target_gear = want;
        }
        if s.gear != 0 {
            let target = self.wheel_rpm(speed) * self.ratio(s.gear).abs();
            s.rpm += (target - s.rpm) * (ENGINE_FOLLOW * dt).min(1.0);
        }
        s.rpm = s.rpm.max(self.idle_rpm);
        if s.gear == s.target_gear && s.gear > 0 {
            let up = s.rpm >= self.change_up_rpm
                && self.change_up_rpm < self.max_rpm
                && (s.gear as usize) < self.gears.len();
            let down = s.rpm <= self.change_down_rpm && s.gear > 1;
            if up || down {
                s.target_gear = s.gear + if up { 1 } else { -1 };
                s.gear = 0;
                s.shift_left = self.gear_change_time;
            }
        } else if s.gear != s.target_gear {
            s.shift_left -= dt;
            if s.shift_left <= 0.0 {
                s.gear = s.target_gear;
            }
        }
        let ratio = self.ratio(s.gear);
        let mut drive =
            throttle * throttle * self.torque(s.rpm) * ratio * self.efficiency / self.wheel_radius;
        if self.wheel_rpm(speed) * ratio.abs() > self.max_rpm {
            drive = 0.0;
        }
        let moving = speed.abs() > 1e-3;
        let engine_brake = if throttle < 1e-6 && moving {
            self.engine_wheels * s.rpm * self.engine_brake / self.wheel_radius
        } else {
            0.0
        };
        let mut retard = (self.brake_torque * brake
            + self.handbrake_torque * hand_brake.clamp(0.0, 1.0))
            / self.wheel_radius
            + engine_brake;
        retard = retard.min(mass * GRAVITY * SURFACE_FRICTION * self.grip);
        let resist = LINEAR_DAMPING * mass * speed.abs() + self.drag * AIR_DENSITY * speed * speed;
        if !moving {
            // At rest: held unless the drive pulls it away, with gravity along
            // the grade: against a drive uphill, with it downhill. A drive down
            // a grade pulls away at a lighter throttle than on the flat, not
            // at a heavier one. Without a drive the vehicle stays put.
            let pull = drive - mass * g_slope;
            if drive == 0.0 || pull * drive.signum() < mass * BREAKAWAY {
                return 0.0;
            }
            return pull / mass;
        }
        drive / mass - speed.signum() * (retard + resist) / mass - g_slope
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(bp: &str, v0: f32, throttle: f32, brake: f32, seconds: f32) -> f32 {
        let p = Powertrain::of(bp).unwrap();
        let mut s = p.state_at(v0);
        let mut v = v0;
        for _ in 0..(seconds / 0.05) as usize {
            let a = p.step(&mut s, p.mass, v, throttle, brake, 0.0, false, 0.0, 0.05);
            v = (v + a * 0.05).max(0.0);
        }
        v
    }

    /// The speed after `seconds` from rest on a grade of `pitch_deg` (nose up
    /// positive), at `throttle`.
    fn from_rest_on(bp: &str, pitch_deg: f32, throttle: f32, seconds: f32) -> f32 {
        let p = Powertrain::of(bp).unwrap();
        let g_slope = GRAVITY * pitch_deg.to_radians().sin();
        let mut s = p.state_at(0.0);
        let mut v = 0.0f32;
        for _ in 0..(seconds / 0.05) as usize {
            let a = p.step(&mut s, p.mass, v, throttle, 0.0, 0.0, false, g_slope, 0.05);
            v = (v + a * 0.05).max(0.0);
        }
        v
    }

    #[test]
    fn a_grade_helps_a_drive_down_it_and_holds_one_up_it() {
        let flat = from_rest_on("vehicle.mini.cooper", 0.0, 0.3, 3.0);
        assert!(flat > 0.0);
        // Down 2.7 degrees, throttle 0.3 pulls away, and faster than on the flat.
        assert!(from_rest_on("vehicle.mini.cooper", -2.7, 0.3, 3.0) > flat);
        // Up 2.7 degrees it does not: the drive is short of gravity and breakaway.
        assert_eq!(from_rest_on("vehicle.mini.cooper", 2.7, 0.3, 3.0), 0.0);
        // Without a drive, a vehicle at rest stays put on a grade.
        assert_eq!(from_rest_on("vehicle.mini.cooper", -2.7, 0.0, 3.0), 0.0);
    }

    /// A made-up car with the torque curve `keys` (rpm, N m), in the shape
    /// of a physics control entry.
    fn synthetic(keys: &[(f32, f32)], max_torque: f32, max_rpm: f32) -> Powertrain {
        let curve: Vec<Json> = keys
            .iter()
            .map(|(x, y)| serde_json::json!({"x": x, "y": y}))
            .collect();
        let wheel = |axle: i64, x: f32| {
            serde_json::json!({"axle_type": axle, "offset_x": x, "wheel_radius": 30.0,
                "max_brake_torque": 1000.0, "affected_by_brake": true,
                "friction_force_multiplier": 3.0})
        };
        Powertrain::from_json(&serde_json::json!({
            "mass": 1000.0, "max_torque": max_torque, "max_rpm": max_rpm, "idle_rpm": 800.0,
            "torque_curve": curve, "forward_gear_ratios": [3.0, 2.0, 1.4, 1.0],
            "final_ratio": 4.0, "transmission_efficiency": 0.9,
            "change_up_rpm": 4500.0, "change_down_rpm": 2000.0,
            "differential_type": 1, "drag_coefficient": 0.0,
            "wheels": [wheel(1, 130.0), wheel(1, 130.0), wheel(2, -130.0), wheel(2, -130.0)],
        }))
        .unwrap()
    }

    /// Rises to its peak at 1650 rpm, between two samples of a 6000 rpm
    /// engine (every 300 rpm), holds it to 4000 and falls to the top.
    const KNEE: [(f32, f32); 4] = [
        (0.0, 100.0),
        (1650.0, 250.0),
        (4000.0, 250.0),
        (6000.0, 150.0),
    ];

    #[test]
    fn samples_the_torque_curve_as_fill_engine_setup_does() {
        let p = synthetic(&KNEE, 400.0, 6000.0);
        // From 0 to max_rpm in steps of max_rpm / 20: 21 samples.
        assert_eq!(p.torque_graph.len(), 21);
        // Each sample is the curve there over its largest key, not over max_torque.
        assert_eq!(p.torque_graph[0], 100.0 / 250.0);
        assert_eq!(p.torque_graph[6], 1.0);
        assert!((p.torque_graph[5] - eval_curve(&KNEE, 1500.0) / 250.0).abs() < 1e-6);
        assert_eq!(p.torque_graph[20], 150.0 / 250.0);
        // On a sample the engine gives the curve's value scaled to max_torque.
        assert!((p.torque(1800.0) - 400.0).abs() < 1e-3);
        // At the knee it reads the line between the samples either side of
        // it, below the peak the curve's keys reach there.
        let (below, above) = (p.torque(1500.0), p.torque(1800.0));
        assert!((p.torque(1650.0) - (below + above) / 2.0).abs() < 1e-3);
        assert!(p.torque(1650.0) < 400.0 - 10.0);
        // Idle holds the rpm up; within 1 rpm of the top the torque is cut.
        assert_eq!(p.torque(100.0), p.torque(800.0));
        assert_eq!(p.torque(5999.5), 0.0);
        assert!(p.torque(5990.0) > 0.0);
    }

    #[test]
    fn a_float_step_past_max_rpm_leaves_20_samples_read_over_19_steps() {
        // 1003 / 20 in float steps sums past 1003 on the last step.
        let p = synthetic(&[(0.0, 0.0), (1003.0, 1003.0)], 1003.0, 1003.0);
        assert_eq!(p.torque_graph.len(), 20);
        // The engine still reads the graph over max_rpm / (samples - 1): the
        // sample taken at 18 x 1003 / 20 rpm stands at 18 x 1003 / 19 rpm.
        let at = 18.0 * 1003.0f32 / 19.0;
        assert!((p.torque(at) - 18.0 * 1003.0 / 20.0).abs() < 1e-2);
    }

    #[test]
    fn the_engine_reads_max_and_idle_rpm_as_whole_numbers() {
        // FSimpleEngineConfig keeps them as uint16.
        let p = synthetic(&KNEE, 400.0, 6000.7);
        assert_eq!(p.engine_max_rpm, 6000.0);
        assert_eq!(p.torque(6000.5), 0.0);
    }

    #[test]
    fn evaluates_keys_in_the_order_they_are_stored() {
        // A lower bound by time, as FRichCurve::Eval searches, on keys out of order.
        let keys = [(0.0, 0.0), (3000.0, 30.0), (1000.0, 10.0), (4000.0, 40.0)];
        // 2000 rpm: the search lands between the last two keys.
        assert_eq!(eval_curve(&keys, 2000.0), 10.0 + 30.0 * (1000.0 / 3000.0));
        assert_eq!(eval_curve(&keys, -1.0), 0.0);
        assert_eq!(eval_curve(&keys, 5000.0), 40.0);
    }

    // CARLA 1.0's step responses (probe on EuroNcapTrack, dt 0.05).
    #[test]
    fn matches_carla_step_responses() {
        // Throttle 0.5 from rest for 15 s: 60.9 km/h.
        assert!((run("vehicle.mini.cooper", 0.0, 0.5, 0.0, 15.0) * 3.6 - 60.9).abs() < 2.0);
        // Throttle 0.2 from rest: does not move.
        assert_eq!(run("vehicle.mini.cooper", 0.0, 0.2, 0.0, 5.0), 0.0);
        // Throttle 0.2 from 50 km/h for 8 s: 48.0 km/h.
        assert!((run("vehicle.mini.cooper", 13.89, 0.2, 0.0, 8.0) * 3.6 - 48.0).abs() < 2.0);
        // A bicycle tops out in first gear: 68.3 km/h.
        assert!((run("vehicle.gazelle.omafiets", 0.0, 1.0, 0.0, 15.0) * 3.6 - 68.3).abs() < 2.0);
        // Full braking from 60 km/h stops a kia.niro in 1.9 s.
        let p = Powertrain::of("vehicle.kia.niro").unwrap();
        let (mut s, mut v, mut t) = (p.state_at(16.67), 16.67f32, 0.0);
        while v > 0.0 && t < 5.0 {
            let a = p.step(&mut s, p.mass, v, 0.0, 1.0, 0.0, false, 0.0, 0.05);
            v = (v + a * 0.05).max(0.0);
            t += 0.05;
        }
        assert!((t - 1.9f32).abs() < 0.3, "stopped after {t} s");
    }
}
