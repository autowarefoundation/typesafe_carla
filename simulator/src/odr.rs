//! The HD map, read with the `xodr` crate (a pure-Rust OpenDRIVE importer:
//! lanes, lane graph, signals, speed limits and the road surface with its
//! elevation, superelevation and lane heights).
//!
//! This module only adapts it to what the simulator asks: where a point is on
//! the road (lane, height, gradient, direction), spawn points, sidewalks,
//! traffic lights and signs. The client builds its own map from the same file
//! (`get_map_data`).
//!
//! `xodr` works in the OpenDRIVE frame (right-handed, z up); CARLA's is
//! left-handed: y and yaw are negated here, at the boundary.

use crate::geo::{self, GeoReference};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use xodr::{Extent, LaneType, ObjectType, Point, RoadNetwork, RoadPosition, Shape, SpeedLimit};

fn to_odr(x: f64, y: f64, z: f64) -> Point {
    Point::new(x as f32, -y as f32, z as f32)
}

fn from_odr(p: Point) -> (f64, f64, f64) {
    (p.x as f64, -p.y as f64, p.z as f64)
}

/// CARLA yaw (degrees) of an OpenDRIVE-frame direction.
fn carla_yaw(dx: f32, dy: f32) -> f64 {
    -(dy as f64).atan2(dx as f64).to_degrees()
}

/// Where a point is on the drivable network.
#[derive(Clone, Debug)]
pub struct RoadPos {
    /// Road surface height under the point.
    pub z: f64,
    /// Height gradient along the lane's direction of travel.
    pub slope: f64,
    /// CARLA yaw (degrees) of the lane's direction of travel.
    pub lane_yaw: f64,
    /// Distance from the point to the lane (0 inside it).
    pub dist: f64,
    pub speed_limit_kmh: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Signal {
    /// The OpenDRIVE `<signal id>` (CARLA's sign id).
    pub id: String,
    /// CARLA location of the board's foot and the yaw it faces.
    pub position: (f64, f64, f64),
    pub yaw: f64,
    pub dynamic: bool,
    pub signal_type: String,
    pub value: Option<f64>,
    /// Where vehicles meet it: a lane and the point on it (`approaches`).
    pub approaches: Vec<Approach>,
    /// Signals with the same key are one group (a junction)...
    pub group_key: String,
    /// ...and, within it, those of one controller turn green together.
    pub controller: Option<usize>,
}

/// A signal's trigger box on one lane, as CARLA places it
/// (`UTrafficLightComponent::InitializeSign`, `UStopSignComponent::InitializeSign`):
/// an oriented box on the lane, `half` its half extents (along the lane,
/// across it, up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Approach {
    /// xodr lane index of the lane the box is on.
    pub lane: usize,
    /// The box's centre on the lane's centre line, in CARLA's frame.
    pub centre: (f64, f64, f64),
    /// CARLA yaw (degrees) of the lane at the centre.
    pub yaw: f64,
    pub half: (f64, f64, f64),
}

/// CARLA's trigger boxes: 1.5 m half length, a quarter of the lane's width
/// across, 1 m half height...
const SIGNAL_BOX_HALF_LENGTH: f64 = 1.5;
const SIGNAL_BOX_HALF_HEIGHT: f64 = 1.0;
/// ...centred this far (reference-line s) before the signal: 1.5 m short of
/// it, so that the box does not reach into the junction.
const SIGNAL_BOX_BACK: f64 = SIGNAL_BOX_HALF_LENGTH + 1.5;

/// Whether a trigger box steps back against its lane's direction of travel
/// (ue58-dev), rather than by the sign of the signal's `<validity>` lane, as
/// if right-hand traffic (ue5-dev, CARLA 1.0): on a left-hand-traffic lane
/// those put it `SIGNAL_BOX_BACK` past the signal, held within the lane.
static BOXES_BY_DIRECTION: AtomicBool = AtomicBool::new(true);

/// The CARLA ref followed unless [`set_carla_ref`] says otherwise: ue58-dev,
/// the client autoware_carla_scenario runs mini-carla with. The statics it
/// sets (`BOXES_BY_DIRECTION`, `world`'s legacy snapshot, `geo`'s mode) start
/// as this ref's.
pub const DEFAULT_CARLA_REF: &str = "ue58-dev";

/// The CARLA ref whose behaviour to follow where refs differ
/// (`BOXES_BY_DIRECTION`, the geolocation: `geo::Mode`). Applies to maps
/// loaded afterwards.
pub fn set_carla_ref(carla_ref: &str) -> Result<(), String> {
    let by_direction = match carla_ref {
        "ue58-dev" => true,
        "1.0" | "ue5-dev" | "0.10.0" => false,
        other => {
            return Err(format!(
                "unknown CARLA ref '{other}' (known: 1.0, ue5-dev, ue58-dev, 0.10.0)"
            ))
        }
    };
    BOXES_BY_DIRECTION.store(by_direction, Ordering::Relaxed);
    crate::world::set_legacy_snapshot(matches!(carla_ref, "1.0" | "ue5-dev"));
    if let Some(mode) = geo::Mode::of(carla_ref) {
        geo::set_mode(mode);
    }
    Ok(())
}

impl Approach {
    /// Whether an oriented box (CARLA frame: centre, yaw in degrees, half
    /// extents) overlaps this one: separating axes in plan, and their height
    /// ranges.
    pub fn overlaps(&self, centre: (f64, f64, f64), yaw: f64, half: (f64, f64, f64)) -> bool {
        if (centre.2 - self.centre.2).abs() > half.2 + self.half.2 {
            return false;
        }
        let axes = |yaw: f64| {
            let (s, c) = yaw.to_radians().sin_cos();
            [(c, s), (-s, c)]
        };
        let (a, b) = (axes(self.yaw), axes(yaw));
        let d = (centre.0 - self.centre.0, centre.1 - self.centre.1);
        let radius = |ax: &[(f64, f64); 2], h: (f64, f64), n: (f64, f64)| {
            h.0 * (ax[0].0 * n.0 + ax[0].1 * n.1).abs()
                + h.1 * (ax[1].0 * n.0 + ax[1].1 * n.1).abs()
        };
        a.iter().chain(b.iter()).all(|&n| {
            (d.0 * n.0 + d.1 * n.1).abs()
                <= radius(&a, (self.half.0, self.half.1), n) + radius(&b, (half.0, half.1), n)
        })
    }
}

impl Signal {
    pub fn is_traffic_light(&self) -> bool {
        self.dynamic && self.signal_type == "1000001"
    }
}

/// A lane drawn as polylines (`OpenDrive::lane_outlines`), CARLA coordinates.
#[derive(Clone, Debug)]
pub struct LaneOutline {
    /// The lane's index in the network.
    pub lane: usize,
    /// Its road's OpenDRIVE id.
    pub road: String,
    /// The junction its road belongs to, if any.
    pub junction: Option<String>,
    /// Its OpenDRIVE lane type (`Driving`, `Sidewalk`, ...).
    pub kind: String,
    pub center: Vec<(f64, f64, f64)>,
    /// The edges on the left and the right of the direction of travel.
    pub left: Vec<(f64, f64, f64)>,
    pub right: Vec<(f64, f64, f64)>,
}

#[derive(Default)]
pub struct OpenDrive {
    pub xml: String,
    net: RoadNetwork,
    pub signals: Vec<Signal>,
    geo: GeoReference,
}

impl OpenDrive {
    pub fn parse(xml: &str) -> Result<OpenDrive, String> {
        Self::parse_with(xml, BOXES_BY_DIRECTION.load(Ordering::Relaxed))
    }

    /// `parse`, with trigger boxes stepping back against the direction of
    /// travel (ue58-dev) or by lane sign (`BOXES_BY_DIRECTION`).
    fn parse_with(xml: &str, boxes_by_direction: bool) -> Result<OpenDrive, String> {
        let (net, prov) =
            xodr::load_str_with_provenance(xml).map_err(|e| format!("invalid OpenDRIVE: {e}"))?;
        let mut od = OpenDrive {
            xml: xml.to_string(),
            net,
            signals: vec![],
            geo: GeoReference::default(),
        };
        let georef = od.net.geo_reference();
        let offset = georef
            .offset
            .map(|o| geo::Offset::new(o.x, o.y, o.z, o.hdg));
        od.geo = GeoReference::parse(georef.proj.as_deref(), offset, geo::mode());
        let ids: HashMap<usize, String> = prov
            .signals
            .iter()
            .map(|p| (p.signal.0, p.od_id.clone()))
            .collect();
        // Where each signal applies on each road: its own `s` on its road, and
        // each `<signalReference>`'s on the reference's road.
        let stations: HashMap<usize, Vec<(String, f64)>> = prov
            .signals
            .iter()
            .map(|p| {
                let own = std::iter::once((p.road_id.clone(), p.s));
                let referred = p.references.iter().map(|r| (r.road_id.clone(), r.s));
                (p.signal.0, own.chain(referred).collect())
            })
            .collect();
        let mut signals = Vec::new();
        for sig in od.net.signals() {
            let lanes: Vec<usize> = sig.lanes.iter().map(|l| l.0).collect();
            let group_key = od.group_key(&lanes, &ids.get(&sig.id.0).cloned().unwrap_or_default());
            let at = stations.get(&sig.id.0).map_or(&[][..], Vec::as_slice);
            let approaches = od.approaches(&lanes, at, boxes_by_direction);
            signals.push(Signal {
                id: ids
                    .get(&sig.id.0)
                    .cloned()
                    .unwrap_or_else(|| sig.id.0.to_string()),
                position: from_odr(sig.position),
                yaw: -(sig.heading as f64).to_degrees(),
                dynamic: sig.dynamic,
                signal_type: sig.kind.clone(),
                value: sig.value,
                approaches,
                group_key,
                controller: sig.controllers.first().map(|c| c.0),
            });
        }
        od.signals = signals;
        Ok(od)
    }

    pub fn road_count(&self) -> usize {
        self.net.roads().len()
    }

    fn junction_of_lane(&self, lane: usize) -> Option<String> {
        let rl = self.net.road_lane(xodr::LaneId(lane))?;
        self.net.road(rl.road)?.junction().map(|j| j.to_string())
    }

    /// The junction a signal's lanes lead into, else the signal itself.
    fn group_key(&self, lanes: &[usize], fallback: &str) -> String {
        for &l in lanes {
            if let Some(j) = self.junction_of_lane(l) {
                return format!("j{j}");
            }
            if let Some(lane) = self.net.lane(xodr::LaneId(l)) {
                for succ in &lane.successors {
                    if let Some(j) = self.junction_of_lane(succ.0) {
                        return format!("j{j}");
                    }
                }
            }
        }
        format!("s{fallback}")
    }

    /// A signal's trigger boxes on `lanes`, as CARLA places them
    /// (`UTrafficLightComponent::InitializeSign`,
    /// `UStopSignComponent::InitializeSign`): on each lane at the road `s`
    /// the signal, or its `<signalReference>`, has on that lane's road
    /// (`stations`) -- its `t`, and where its board stands, play no part --
    /// or, for a signal in a junction, at the end of the one lane leading
    /// into it, so that vehicles meet it before the junction -- moved
    /// `SIGNAL_BOX_BACK` along the reference line, back for right-hand
    /// traffic (`BOXES_BY_DIRECTION`), within the lane's section.
    fn approaches(
        &self,
        lanes: &[usize],
        stations: &[(String, f64)],
        by_direction: bool,
    ) -> Vec<Approach> {
        let mut out: Vec<Approach> = Vec::new();
        for &l in lanes {
            let (Some(lane), Some(rl)) = (
                self.net.lane(xodr::LaneId(l)),
                self.net.road_lane(xodr::LaneId(l)),
            ) else {
                continue;
            };
            let Some(road) = self.net.road(rl.road) else {
                continue;
            };
            let Some(&(_, at)) = stations.iter().find(|(id, _)| id == road.od_id()) else {
                continue;
            };
            let (mut box_lane, mut s) = (lane, at);
            if self.junction_of_lane(l).is_some() && lane.predecessors.len() == 1 {
                let p = lane.predecessors[0].0;
                if self.junction_of_lane(p).is_none() {
                    if let Some(pl) = self.net.lane(xodr::LaneId(p)) {
                        if let Some((s0, s1)) = self.lane_road_range(pl) {
                            box_lane = pl;
                            // The predecessor's end where it meets the junction.
                            s = match pl.direction {
                                xodr::Direction::Backward => s0,
                                _ => s1,
                            };
                        }
                    }
                }
            }
            if box_lane.kind != LaneType::Driving {
                continue;
            }
            // Before the signal: s less SIGNAL_BOX_BACK, or more.
            let step_down = if by_direction {
                box_lane.direction != xodr::Direction::Backward
            } else {
                rl.od_id < 0
            };
            let Some(a) = self.signal_box(box_lane, s, step_down) else {
                continue;
            };
            let near = |o: &Approach| {
                o.lane == a.lane && (o.centre.0 - a.centre.0).hypot(o.centre.1 - a.centre.1) < 0.5
            };
            if !out.iter().any(near) {
                out.push(a);
            }
        }
        out
    }

    /// The road `s` at a lane's two ends (its section's range).
    fn lane_road_range(&self, lane: &xodr::Lane) -> Option<(f64, f64)> {
        let road = self.net.road_lane(lane.id)?.road;
        let len = lane.center.length();
        let a = self
            .net
            .road_position_on(road, lane.center.point_at(0.0))?
            .s;
        let b = self
            .net
            .road_position_on(road, lane.center.point_at(len))?
            .s;
        Some((a.min(b), a.max(b)))
    }

    /// The trigger box on `lane` for a signal at road `s`: centred
    /// `SIGNAL_BOX_BACK` from it along the reference line (to a smaller `s`
    /// when `step_down`), held within the lane's section, as wide as a
    /// quarter of the lane at `s`.
    fn signal_box(&self, lane: &xodr::Lane, s: f64, step_down: bool) -> Option<Approach> {
        const EPSILON: f64 = 0.00001;
        let road = self.net.road_lane(lane.id)?.road;
        let (s0, s1) = self.lane_road_range(lane)?;
        // The lane `s` whose point stands at road `s`. Road `s` runs
        // monotonically along a lane within its section, so bisect on it
        // rather than project the reference point, which a varying lane
        // offset or width would move along the lane.
        let len = lane.center.length();
        let road_s = |l: f32| -> Option<f64> {
            Some(self.net.road_position_on(road, lane.center.point_at(l))?.s)
        };
        let (start, end) = (road_s(0.0)?, road_s(len)?);
        let lane_s_at = |s: f64| -> Option<f32> {
            let (mut lo, mut hi) = (0.0f32, len);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if (road_s(mid)? < s) == (start < end) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            Some(0.5 * (lo + hi))
        };
        let width = lane.width_at(lane_s_at(s.clamp(s0, s1))?) as f64;
        let back = if step_down {
            -SIGNAL_BOX_BACK
        } else {
            SIGNAL_BOX_BACK
        };
        let centre_s = (s + back).clamp(s0 + EPSILON, s1 - EPSILON);
        let sample = lane.sample_at(lane_s_at(centre_s)?);
        Some(Approach {
            lane: lane.id.0,
            centre: from_odr(sample.point),
            yaw: carla_yaw(sample.heading.x, sample.heading.y),
            half: (
                SIGNAL_BOX_HALF_LENGTH,
                (0.25 * width).max(0.01),
                SIGNAL_BOX_HALF_HEIGHT,
            ),
        })
    }

    fn lane_slope(&self, lane: &xodr::Lane, s: f32) -> f64 {
        let len = lane.center.length();
        let (a, b) = ((s - 0.5).max(0.0), (s + 0.5).min(len));
        if b - a < 1e-3 {
            return 0.0;
        }
        let g = ((lane.center.point_at(b).z - lane.center.point_at(a).z) / (b - a)) as f64;
        if lane.direction == xodr::Direction::Backward {
            -g
        } else {
            g
        }
    }

    fn travel_yaw(lane: &xodr::Lane, heading: xodr::Vector) -> f64 {
        let yaw = carla_yaw(heading.x, heading.y);
        if lane.direction == xodr::Direction::Backward {
            yaw + 180.0
        } else {
            yaw
        }
    }

    /// Every lane's outline in CARLA coordinates, sampled every `step`
    /// metres (and at both ends) along its centerline, for drawing the map:
    /// its centerline and its two edges, in the direction traffic runs.
    pub fn lane_outlines(&self, step: f32) -> Vec<LaneOutline> {
        let step = if step.is_finite() && step > 0.05 {
            step
        } else {
            0.05
        };
        let mut out = Vec::with_capacity(self.net.lanes().len());
        for lane in self.net.lanes() {
            let len = lane.center.length();
            let n = ((len / step).ceil() as usize).max(1);
            let mut stations: Vec<f32> = (0..=n).map(|i| len * i as f32 / n as f32).collect();
            if lane.direction == xodr::Direction::Backward {
                stations.reverse();
            }
            let (mut center, mut left, mut right) = (vec![], vec![], vec![]);
            for s in stations {
                let sample = lane.sample_at(s);
                let (hx, hy) = (sample.heading.x, sample.heading.y);
                let norm = hx.hypot(hy).max(1e-6);
                // The left normal in the OpenDRIVE frame (right-handed).
                let (nx, ny) = (-hy / norm, hx / norm);
                let half = 0.5 * lane.width_at(s);
                let backward = lane.direction == xodr::Direction::Backward;
                let side = if backward { -half } else { half };
                let p = sample.point;
                let at = |o: f32| from_odr(Point::new(p.x + nx * o, p.y + ny * o, p.z));
                center.push(from_odr(p));
                left.push(at(side));
                right.push(at(-side));
            }
            let road = self
                .net
                .road_lane(lane.id)
                .and_then(|rl| self.net.road(rl.road));
            out.push(LaneOutline {
                lane: lane.id.0,
                road: road.map(|r| r.od_id().to_string()).unwrap_or_default(),
                junction: road.and_then(|r| r.junction()).map(|j| j.to_string()),
                kind: format!("{:?}", lane.kind),
                center,
                left,
                right,
            });
        }
        out
    }

    /// The drivable lane at a CARLA point (`z` picks between stacked roads).
    pub fn locate(&self, x: f64, y: f64, z: f64) -> Option<RoadPos> {
        self.locate_within(x, y, z, f64::INFINITY)
    }

    /// [`Self::locate`], but `None` where the nearest lane is farther than
    /// `reach` (m, its [`RoadPos::dist`]) from the point, without asking for
    /// the surface height there. Off a lane, that height is a search for the
    /// road surface nearest the point in 3D, whose cost grows with the roads
    /// within the point's distance to it: under a large map (where clients
    /// park actors out of the scene) that is every road, for an answer a
    /// caller that only takes a lane within `reach` throws away.
    pub fn locate_within(&self, x: f64, y: f64, z: f64, reach: f64) -> Option<RoadPos> {
        let p = to_odr(x, y, z);
        let (id, proj) = self.net.nearest_lane(p)?;
        let lane = self.net.lane(id)?;
        let sample = lane.sample_at(proj.s);
        let half = lane.width_at(proj.s) * 0.5;
        let lateral = (proj.offset.abs() - half).max(0.0);
        let along = if proj.s <= 0.0 || proj.s >= lane.center.length() {
            (proj.point - p).length()
        } else {
            0.0
        };
        let dist = lateral.max(along) as f64;
        if dist > reach {
            return None;
        }
        let speed = self.net.speed_limit_at(id, proj.s).and_then(|l| match l {
            SpeedLimit::Max(ms) => Some(ms as f64 * 3.6),
            SpeedLimit::Unlimited => None,
        });
        Some(RoadPos {
            // Inside the lane, its banked surface through the centerline;
            // elsewhere the full road-surface query (several times dearer).
            z: if lateral == 0.0 {
                (sample.point.z + proj.offset * sample.bank.tan()) as f64
            } else {
                self.surface_z(p).unwrap_or(sample.point.z as f64)
            },
            slope: self.lane_slope(lane, proj.s),
            lane_yaw: Self::travel_yaw(lane, sample.heading),
            dist,
            speed_limit_kmh: speed,
        })
    }

    /// Road surface height (any lane, sidewalks included) under a CARLA
    /// point; `None` off the roads.
    pub fn height(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        let p = to_odr(x, y, z);
        // Beyond the outermost lane: the nearest driving surface.
        self.surface_z(p)
            .or_else(|| self.net.sample_near(p).map(|s| s.point.z as f64))
    }

    /// Height of the road surface (any lane) under `p`, if `p` is over a road.
    fn surface_z(&self, p: Point) -> Option<f64> {
        let at: RoadPosition = self.net.road_position(p)?;
        let q = self.net.road_point(at)?;
        (((q.x - p.x).powi(2) + (q.y - p.y).powi(2)).sqrt() <= 1.0).then_some(q.z as f64)
    }

    /// Recommended spawn points: (x, y, z, yaw) in CARLA's frame, on the
    /// driving lanes outside junctions, every 30 m.
    pub fn spawn_points(&self) -> Vec<(f64, f64, f64, f64)> {
        let mut out = Vec::new();
        for lane in self.net.driving_lanes() {
            if self.junction_of_lane(lane.id.0).is_some() || lane.kind != LaneType::Driving {
                continue;
            }
            let len = lane.center.length();
            let mut s = 6.0;
            while s < len - 6.0 {
                let smp = lane.sample_at(s);
                let (x, y, z) = from_odr(smp.point);
                out.push((x, y, z + 0.3, Self::travel_yaw(lane, smp.heading)));
                s += 30.0;
            }
        }
        out.iter_mut().for_each(|p| p.3 = normalize_deg(p.3));
        out
    }

    /// Points along the sidewalks (CARLA frame), every 5 m.
    pub fn sidewalk_points(&self) -> Vec<(f64, f64, f64)> {
        let mut out = Vec::new();
        for lane in self.net.lanes() {
            if lane.kind != LaneType::Sidewalk || self.junction_of_lane(lane.id.0).is_some() {
                continue;
            }
            let len = lane.center.length();
            let mut s = 2.0;
            while s < len - 2.0 {
                out.push(from_odr(lane.center.point_at(s)));
                s += 5.0;
            }
        }
        out
    }

    /// The map's scene lights (`lights.rs`): its `streetLamp` and
    /// `building` objects, and, on a map without street lamps, a lamp every
    /// [`LAMP_SPACING`] metres along both outer edges of each road outside
    /// junctions, [`LAMP_SETBACK`] metres beyond its outermost lane and
    /// [`LAMP_HEIGHT`] metres up, leaving out any that would stand over a
    /// driving lane (of another road). CARLA's towns place their lamps in the
    /// level, not in the OpenDRIVE, so the placement is mini-carla's own; it
    /// is deterministic (the network's order).
    pub fn lamps(&self) -> Vec<Lamp> {
        let mut out = Vec::new();
        for o in self.net.objects() {
            let building = match o.kind {
                ObjectType::StreetLamp => false,
                ObjectType::Building => true,
                _ => continue,
            };
            let Some((base, height)) = object_anchor(&o.shape) else {
                continue;
            };
            // A lamp's light at its top; a building's halfway up.
            let up = match (building, height) {
                (false, Some(h)) if h > 0.0 => h as f64,
                (false, _) => LAMP_HEIGHT,
                (true, Some(h)) if h > 0.0 => 0.5 * h as f64,
                (true, _) => BUILDING_LIGHT_HEIGHT,
            };
            let (x, y, z) = from_odr(base);
            out.push(Lamp {
                position: (x, y, z + up),
                building,
            });
        }
        if !out.iter().any(|l| !l.building) {
            out.extend(self.road_lamps());
        }
        out
    }

    /// Whether `p` (the network's frame) is on a driving lane: within the
    /// width of the driving lane whose centerline is nearest, along it.
    fn over_driving_lane(&self, p: Point) -> bool {
        let Some((id, proj)) = self.net.nearest_lane(p) else {
            return false;
        };
        let Some(lane) = self.net.lane(id) else {
            return false;
        };
        let len = lane.center.length();
        proj.s > 0.0 && proj.s < len && proj.offset.abs() <= 0.5 * lane.width_at(proj.s)
    }

    /// Lamps along the outer edges of the roads outside junctions (`lamps`),
    /// but none over a driving lane.
    fn road_lamps(&self) -> Vec<Lamp> {
        // The outermost lane of each side of each lane section.
        let mut outer: std::collections::BTreeMap<(usize, usize, bool), (i32, usize)> =
            std::collections::BTreeMap::new();
        for lane in self.net.lanes() {
            let Some(rl) = self.net.road_lane(lane.id) else {
                continue;
            };
            if rl.od_id == 0 || self.net.road(rl.road).and_then(|r| r.junction()).is_some() {
                continue;
            }
            let key = (rl.road.0, rl.section, rl.od_id > 0);
            let e = outer.entry(key).or_insert((0, lane.id.0));
            if rl.od_id.abs() > e.0 {
                *e = (rl.od_id.abs(), lane.id.0);
            }
        }
        let mut out = Vec::new();
        for ((_, _, left), (_, id)) in outer {
            let Some(lane) = self.net.lane(xodr::LaneId(id)) else {
                continue;
            };
            let len = lane.center.length();
            if len < LAMP_SPACING / 3.0 {
                continue;
            }
            let n = (len / LAMP_SPACING).round().max(1.0) as usize;
            for k in 0..n {
                let s = len * (k as f32 + 0.5) / n as f32;
                let sample = lane.sample_at(s);
                let (hx, hy) = (sample.heading.x, sample.heading.y);
                let norm = hx.hypot(hy).max(1e-6);
                // The left normal of the reference line (+t), outwards for a
                // lane left of it.
                let (nx, ny) = (-hy / norm, hx / norm);
                let side = if left { 1.0 } else { -1.0 };
                let o = side * (0.5 * lane.width_at(s) + LAMP_SETBACK);
                let p = sample.point;
                let at = Point::new(p.x + nx * o, p.y + ny * o, p.z);
                // Another road's lane may run there (a road beside this
                // one, a carriageway of its own): no lamp over traffic.
                if self.over_driving_lane(at) {
                    continue;
                }
                let (x, y, z) = from_odr(at);
                out.push(Lamp {
                    position: (x, y, z + LAMP_HEIGHT),
                    building: false,
                });
            }
        }
        out
    }

    /// How far ahead (m, along the lane's direction of travel) the vehicle at
    /// `pos` is from where `sig` takes effect on its lane, if it applies.
    /// Geolocation (latitude, longitude, altitude) of a CARLA point, as the
    /// GNSS sensor of the CARLA ref followed reads it (`geo`).
    pub fn geolocation(&self, x: f64, y: f64, z: f64) -> (f64, f64, f64) {
        self.geo.geolocation(x, y, z)
    }
}

/// A scene light of the map (`OpenDrive::lamps`): where its light is (CARLA
/// frame) and whether it is a building's (else a street lamp).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lamp {
    pub position: (f64, f64, f64),
    pub building: bool,
}

/// Metres between two lamps along a road edge (`OpenDrive::lamps`).
pub const LAMP_SPACING: f32 = 30.0;
/// Metres beyond the outermost lane a road's lamps stand.
pub const LAMP_SETBACK: f32 = 0.5;
/// Height (m) of a street lamp's light over the road, when the map gives none.
pub const LAMP_HEIGHT: f64 = 6.0;
/// Height (m) of a building's light, when the map gives the building none.
pub const BUILDING_LIGHT_HEIGHT: f64 = 3.0;

/// An object's base point (the network's frame) and its height, if given.
fn object_anchor(shape: &Shape) -> Option<(Point, Option<f32>)> {
    let centroid = |pts: &[Point]| {
        let n = pts.len().max(1) as f32;
        let (x, y, z) = pts
            .iter()
            .fold((0.0, 0.0, 0.0), |(x, y, z), p| (x + p.x, y + p.y, z + p.z));
        Point::new(x / n, y / n, z / n)
    };
    match shape {
        Shape::Solid {
            position, extent, ..
        } => {
            let h = match extent {
                Some(Extent::Box { height, .. }) | Some(Extent::Cylinder { height, .. }) => {
                    Some(*height)
                }
                _ => None,
            };
            Some((*position, h))
        }
        Shape::Outline { corners, .. } if !corners.is_empty() => {
            let base: Vec<Point> = corners.iter().map(|c| c.base).collect();
            let h = corners
                .iter()
                .map(|c| c.top.z - c.base.z)
                .fold(0.0f32, f32::max);
            Some((centroid(&base), Some(h)))
        }
        Shape::Sweep { sections, .. } if !sections.is_empty() => {
            let base: Vec<Point> = sections
                .iter()
                .flat_map(|s| [s.left.base, s.right.base])
                .collect();
            let h = sections
                .iter()
                .map(|s| s.left.top.z - s.left.base.z)
                .fold(0.0f32, f32::max);
            Some((centroid(&base), Some(h)))
        }
        Shape::Skeleton { lines } => {
            let pts: Vec<&xodr::SkeletonVertex> = lines.iter().flatten().collect();
            let lowest = pts
                .iter()
                .map(|v| v.position.z)
                .fold(f32::INFINITY, f32::min);
            let highest = pts
                .iter()
                .map(|v| v.position.z)
                .fold(f32::NEG_INFINITY, f32::max);
            let base = pts.iter().find(|v| v.ground).or(pts.first())?.position;
            Some((
                Point::new(base.x, base.y, lowest.min(base.z)),
                Some(highest - lowest.min(base.z)),
            ))
        }
        _ => None,
    }
}

pub fn normalize_deg(a: f64) -> f64 {
    let mut a = a.rem_euclid(360.0);
    if a > 180.0 {
        a -= 360.0;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    const XODR: &str = r#"<?xml version="1.0"?>
<OpenDRIVE><header revMajor="1" revMinor="4"><geoReference><![CDATA[+proj=tmerc +lat_0=49 +lon_0=8]]></geoReference></header>
<road id="1" length="100" junction="-1">
 <type s="0" type="town"><speed max="50" unit="km/h"/></type>
 <planView><geometry s="0" x="0" y="0" hdg="0" length="50"><line/></geometry>
 <geometry s="50" x="50" y="0" hdg="0" length="50"><arc curvature="0.01"/></geometry></planView>
 <elevationProfile><elevation s="0" a="1" b="0.1" c="0" d="0"/></elevationProfile>
 <lanes><laneSection s="0"><left><lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></left>
 <center><lane id="0" type="none"/></center>
 <right><lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>
 <lane id="-2" type="sidewalk"><width sOffset="0" a="2" b="0" c="0" d="0"/></lane></right></laneSection></lanes>
</road></OpenDRIVE>"#;

    #[test]
    fn lamps_line_the_outer_edges_of_a_road_without_any() {
        let od = OpenDrive::parse(XODR).unwrap();
        let lamps = od.lamps();
        // 100 m of road, a lamp every 30 m on each side: 3 a side.
        assert_eq!(lamps.len(), 6, "{lamps:?}");
        assert!(lamps.iter().all(|l| !l.building));
        // On the straight: the left side 3.5 + 0.5 m left of the reference
        // line (CARLA y negative), the right side past the sidewalk.
        let first: Vec<&Lamp> = lamps.iter().filter(|l| l.position.0 < 50.0).collect();
        assert!(!first.is_empty());
        for l in first {
            let (x, y, z) = l.position;
            let ground = 1.0 + 0.1 * x;
            assert!((z - ground - LAMP_HEIGHT).abs() < 1e-2, "{:?}", l.position);
            assert!(
                (y + 4.0).abs() < 1e-3 || (y - 6.0).abs() < 1e-3,
                "{:?}",
                l.position
            );
        }
        assert_eq!(od.lamps(), lamps, "deterministic");
    }

    /// A road right beside another: no lamp of one over the other's lane.
    #[test]
    fn no_lamp_over_a_neighbouring_roads_lane() {
        let beside = r#"<road id="2" length="100" junction="-1">
 <planView><geometry s="0" x="0" y="-8" hdg="0" length="100"><line/></geometry></planView>
 <lanes><laneSection s="0"><left><lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></left>
 <center><lane id="0" type="none"/></center></laneSection></lanes>
</road></OpenDRIVE>"#;
        let xml = XODR.replace("</OpenDRIVE>", beside);
        let od = OpenDrive::parse(&xml).unwrap();
        let lamps = od.lamps();
        assert!(!lamps.is_empty());
        for l in &lamps {
            let (x, y, z) = l.position;
            let on_lane = od
                .locate(x, y, z - LAMP_HEIGHT)
                .is_some_and(|p| p.dist < 1e-3);
            assert!(!on_lane, "{l:?} stands over a driving lane");
        }
        // Road 1's right edge (CARLA y = 6, inside road 2's lane) has no
        // lamp on the straight; road 2's outer edge (y = 4) has.
        assert!(!lamps
            .iter()
            .any(|l| l.position.0 < 50.0 && (l.position.1 - 6.0).abs() < 1e-3));
        assert!(lamps.iter().any(|l| (l.position.1 - 4.0).abs() < 1e-3));
    }

    #[test]
    fn a_maps_street_lamps_and_buildings_are_its_lights() {
        let xml = XODR.replace(
            "</lanes>",
            r#"</lanes><objects>
             <object id="7" type="streetLamp" s="10" t="-6" zOffset="0" height="8" hdg="0"/>
             <object id="8" type="building" s="40" t="20" zOffset="0" length="10" width="10" height="12" hdg="0"/>
             </objects>"#,
        );
        let od = OpenDrive::parse(&xml).unwrap();
        let lamps = od.lamps();
        assert_eq!(lamps.len(), 2, "{lamps:?}");
        let lamp = lamps.iter().find(|l| !l.building).unwrap();
        let (x, y, z) = lamp.position;
        assert!(
            (x - 10.0).abs() < 1e-3 && (y - 6.0).abs() < 1e-3,
            "{lamp:?}"
        );
        assert!((z - (2.0 + 8.0)).abs() < 1e-2, "{lamp:?}");
        let building = lamps.iter().find(|l| l.building).unwrap();
        let (x, y, z) = building.position;
        assert!(
            (x - 40.0).abs() < 1e-3 && (y + 20.0).abs() < 1e-3,
            "{building:?}"
        );
        assert!((z - (5.0 + 6.0)).abs() < 1e-2, "{building:?}");
    }

    #[test]
    fn locate_on_line() {
        let od = OpenDrive::parse(XODR).unwrap();
        // CARLA y = -OpenDRIVE y: 1.75 m right of the reference line.
        let p = od.locate(20.0, 1.75, 3.0).unwrap();
        assert!((p.z - 3.0).abs() < 1e-3, "{}", p.z);
        assert!((p.slope - 0.1).abs() < 1e-3);
        assert!(p.lane_yaw.abs() < 1e-3);
        assert!(p.dist < 1e-3);
        assert!((p.speed_limit_kmh.unwrap() - 50.0).abs() < 1e-3);
        // The left lane runs the other way, downhill.
        let q = od.locate(20.0, -1.75, 3.0).unwrap();
        assert!(
            (normalize_deg(q.lane_yaw) - 180.0).abs() < 1e-3
                || (normalize_deg(q.lane_yaw) + 180.0).abs() < 1e-3
        );
        assert!((q.slope + 0.1).abs() < 1e-3);
        // Sidewalk height.
        assert!((od.height(20.0, 4.5, 3.0).unwrap() - 3.0).abs() < 1e-3);
    }

    #[test]
    fn locate_within_is_locate_held_to_its_reach() {
        let od = OpenDrive::parse(XODR).unwrap();
        // On a lane, beside one, past its end, far off the roads, and under
        // the map: the same answer as `locate` within the reach, none past it.
        for (x, y, z) in [
            (20.0, 1.75, 3.0),
            (20.0, 12.0, 3.0),
            (20.0, 40.0, 3.0),
            (-15.0, 1.75, 0.0),
            (20.0, 400.0, 0.0),
            (20.0, 1.75, -2000.0),
            (20.0, 25.0, -2000.0),
            (300.0, 300.0, -2000.0),
        ] {
            let all = od.locate(x, y, z).unwrap();
            for reach in [0.0, 10.0, 30.0, f64::INFINITY] {
                let held = od.locate_within(x, y, z, reach);
                assert_eq!(
                    held.as_ref().map(|p| (p.z, p.slope, p.lane_yaw, p.dist)),
                    (all.dist <= reach).then_some((all.z, all.slope, all.lane_yaw, all.dist)),
                    "({x}, {y}, {z}) within {reach} m"
                );
            }
        }
    }

    #[test]
    fn locate_on_arc() {
        let od = OpenDrive::parse(XODR).unwrap();
        let k: f64 = 0.01;
        let h = k * 30.0;
        let (x, y) = (50.0 + h.sin() / k, -(h.cos() - 1.0) / k);
        // On the reference line: between the two lanes.
        let p = od.locate(x, -y, 9.0).unwrap();
        assert!((p.z - 9.0).abs() < 0.05, "{}", p.z);
    }

    #[test]
    fn banked_lane_height_matches_surface() {
        // A road banked 5% (raised to the left), both lanes driven.
        let xodr = XODR.replace("<lanes>", "<lateralProfile><superelevation s=\"0\" a=\"0.05\" b=\"0\" c=\"0\" d=\"0\"/></lateralProfile><lanes>");
        let od = OpenDrive::parse(&xodr).unwrap();
        for y in [0.5, 1.75, 3.0, -0.5, -1.75, -3.0] {
            let fast = od.locate(20.0, y, 3.0).unwrap().z;
            let full = od.surface_z(to_odr(20.0, y, 3.0)).unwrap();
            assert!((fast - full).abs() < 0.01, "y={y}: {fast} vs {full}");
        }
    }

    #[test]
    fn spawn_points_exist() {
        let od = OpenDrive::parse(XODR).unwrap();
        assert!(!od.spawn_points().is_empty());
        assert!(!od.sidewalk_points().is_empty());
    }

    #[test]
    fn geolocation_origin() {
        let od = OpenDrive::parse(XODR).unwrap();
        let (lat, lon, _) = od.geolocation(0.0, 0.0, 0.0);
        // Within LibCarla's series' own error (0.3 mm at the origin).
        assert!(
            (lat - 49.0).abs() < 1e-8 && (lon - 8.0).abs() < 1e-9,
            "{lat} {lon}"
        );
        let (lat2, _, _) = od.geolocation(0.0, -1000.0, 0.0); // north
        assert!(lat2 > lat);
    }

    /// `XODR` with a traffic light at `s` of road 1 for lane `lane`, its
    /// lanes driven by `rule` traffic.
    fn with_light(s: f64, lane: i32, rule: &str) -> String {
        let t = if lane < 0 { -3.0 } else { 3.0 };
        XODR.replace(
            "junction=\"-1\">",
            &format!("junction=\"-1\" rule=\"{rule}\">"),
        )
        .replace(
            "</lanes>",
            &format!(
                "</lanes><signals><signal s=\"{s}\" t=\"{t}\" id=\"7\" name=\"\" \
                 dynamic=\"yes\" orientation=\"{}\" zOffset=\"2\" country=\"OpenDRIVE\" \
                 type=\"1000001\" subtype=\"-1\"><validity fromLane=\"{lane}\" \
                 toLane=\"{lane}\"/></signal></signals>",
                if lane < 0 { "+" } else { "-" }
            ),
        )
    }

    /// The point of lane `t` (left of the reference line) at reference `s`
    /// of road 1, in CARLA's frame.
    fn road1_at(s: f64, t: f64) -> (f64, f64) {
        let (x, y, h) = if s <= 50.0 {
            (s, 0.0, 0.0)
        } else {
            let k = 0.01;
            let h = k * (s - 50.0);
            (50.0 + h.sin() / k, (1.0 - h.cos()) / k, h)
        };
        (x - t * h.sin(), -(y + t * h.cos()))
    }

    fn light_box(od: &OpenDrive) -> Approach {
        let lights: Vec<_> = od.signals.iter().filter(|s| s.is_traffic_light()).collect();
        assert_eq!(lights.len(), 1);
        assert_eq!(lights[0].approaches.len(), 1);
        lights[0].approaches[0]
    }

    #[test]
    fn a_trigger_box_steps_back_along_the_reference_line() {
        // On the arc, the outer lane's centre is longer than the reference
        // line: CARLA steps back 3 m of reference-line s, not of the lane.
        let od = OpenDrive::parse_with(&with_light(90.0, -1, "RHT"), false).unwrap();
        let b = light_box(&od);
        let (x, y) = road1_at(87.0, -1.75);
        assert!(
            (b.centre.0 - x).hypot(b.centre.1 - y) < 0.02,
            "{:?} vs {x} {y}",
            b.centre
        );
        assert!((b.half.0 - 1.5).abs() < 1e-9 && (b.half.1 - 0.875).abs() < 1e-3);
        assert!((b.half.2 - 1.0).abs() < 1e-9);
        assert!((normalize_deg(b.yaw) - normalize_deg(-(0.37f64).to_degrees())).abs() < 0.5);
        // A box overlaps a vehicle (4.6 m by 2 m) on it, not one past its
        // end, nor one in the lane beside it.
        let b = light_box(&OpenDrive::parse_with(&with_light(40.0, -1, "RHT"), false).unwrap());
        let vehicle = (2.3, 1.0, 0.7);
        let z = b.centre.2 + 0.7;
        assert!(b.overlaps((37.0 + 1.5 + 2.3 - 0.05, 1.75, z), 0.0, vehicle));
        assert!(!b.overlaps((37.0 + 1.5 + 2.3 + 0.05, 1.75, z), 0.0, vehicle));
        assert!(b.overlaps((37.0, 1.75 - 0.875 - 1.0 + 0.05, z), 0.0, vehicle));
        assert!(!b.overlaps((37.0, -1.75, z), 0.0, vehicle));
        // Nor one on a road 3 m above it.
        assert!(!b.overlaps((37.0, 1.75, z + 3.0), 0.0, vehicle));
    }

    #[test]
    fn on_a_left_hand_traffic_lane_the_refs_differ() {
        // Lane 1 of a left-hand-traffic road runs along +s. CARLA 1.0 and
        // ue5-dev step back by the lane's sign, as if it ran against +s: 3 m
        // past the signal. ue58-dev steps back against its travel.
        let xodr = with_light(40.0, 1, "LHT");
        let lane_sign = light_box(&OpenDrive::parse_with(&xodr, false).unwrap());
        let (x, y) = road1_at(43.0, 1.75);
        assert!((lane_sign.centre.0 - x).hypot(lane_sign.centre.1 - y) < 0.02);
        let by_direction = light_box(&OpenDrive::parse_with(&xodr, true).unwrap());
        let (x, y) = road1_at(37.0, 1.75);
        assert!((by_direction.centre.0 - x).hypot(by_direction.centre.1 - y) < 0.02);
        // Right-hand traffic: both step back against travel.
        for by_direction in [false, true] {
            let xodr = with_light(40.0, 1, "RHT");
            let b = light_box(&OpenDrive::parse_with(&xodr, by_direction).unwrap());
            let (x, y) = road1_at(43.0, 1.75);
            assert!((b.centre.0 - x).hypot(b.centre.1 - y) < 0.02);
        }
    }

    #[test]
    fn a_trigger_box_is_at_the_signal_s_wherever_its_board_stands() {
        // A head over the far side of a junction, or its post far off the
        // road: CARLA puts the box on each `<validity>` lane at the signal's
        // `s`, and reads nothing of its `t` (InitializeSign).
        let near = light_box(&OpenDrive::parse_with(&with_light(40.0, -1, "RHT"), false).unwrap());
        let far = OpenDrive::parse_with(
            &with_light(40.0, -1, "RHT").replace("t=\"-3\"", "t=\"-39\""),
            false,
        )
        .unwrap();
        assert_eq!(light_box(&far), near);
    }

    #[test]
    fn a_trigger_box_stays_within_its_lane() {
        // 1 m from the road's start: the box's centre is held at it.
        let od = OpenDrive::parse_with(&with_light(1.0, -1, "RHT"), false).unwrap();
        let b = light_box(&od);
        let (x, y) = road1_at(0.0, -1.75);
        assert!(
            (b.centre.0 - x).hypot(b.centre.1 - y) < 0.02,
            "{:?}",
            b.centre
        );
    }

    #[test]
    fn a_trigger_box_keeps_reference_s_under_a_varying_lane_offset() {
        // The lanes drift left 0.2 m per metre: the box still stands at
        // reference s 37 (and is as wide as the lane there).
        let xodr = with_light(40.0, -1, "RHT")
            .replace(" t=\"-3\"", " t=\"5\"")
            .replace(
                "<lanes>",
                "<lanes><laneOffset s=\"0\" a=\"0\" b=\"0.2\" c=\"0\" d=\"0\"/>",
            );
        let b = light_box(&OpenDrive::parse_with(&xodr, false).unwrap());
        let (x, y) = road1_at(37.0, 0.2 * 37.0 - 1.75);
        assert!(
            (b.centre.0 - x).hypot(b.centre.1 - y) < 0.05,
            "{:?} vs {x} {y}",
            b.centre
        );
        assert!((b.half.1 - 0.875).abs() < 1e-3, "{:?}", b.half);
    }

    #[test]
    fn an_unknown_carla_ref_is_refused() {
        assert!(set_carla_ref("0.9.16").is_err());
    }
}
