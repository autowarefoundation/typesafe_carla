//! The scene lights (street and building lights) and the day/night cycle:
//! CARLA's `UCarlaLightSubsystem` and the light switching of its weather,
//! behind the light manager RPCs `query_lights_state`, `update_lights_state`
//! and `update_day_night_cycle`.
//!
//! The lights come from the map (`OpenDrive::lamps`). Each is a
//! `carla::rpc::LightState`: an id, a location, an intensity, a group
//! (`LightGroup`), a colour and on/off. A client's `carla::client::LightManager`
//! fetches them all (`query_lights_state`) when it connects and whenever a
//! world snapshot says a light update is pending (`SimulationState`'s
//! `PendingLightUpdate`), and sends the lights it changed on its next tick
//! (`update_lights_state`).
//!
//! As CARLA's subsystem does, the server keeps one "needs an update" flag
//! per client key (LibCarla sends the address it connected to, so every
//! client of one address shares a key): a client's change sets the flag of
//! every other key (none with `discard_client`), a query clears the querying
//! key's, and the snapshot reports an update pending while any is set.
//! A key whose flag stays set for [`STALE_CLIENT_FRAMES`] frames is dropped:
//! a live LibCarla client queries at the first snapshot that has the flag, so
//! such a key is a client that has gone (or an address no one uses any
//! more), which would otherwise keep every other client re-querying every
//! tick. A client that comes back is a key again at its next query.
//!
//! Loading a map (`load_world`, `reload_world`) starts afresh, as CARLA's
//! level does with its own subsystem and weather actor: the new map's lights,
//! no client keys (LibCarla's light manager queries the new episode's lights
//! when it moves to it) and the day/night cycle on, whatever it was before.
//!
//! The day/night cycle (on by default, `update_day_night_cycle`): street and
//! building lights switch on when the sun goes below the horizon (sun
//! altitude below 0) and off when it comes back up, when the weather is set.
//! Lights a client switched stay as they are until the next such change.
//! Turning the cycle off stops the switching; turned back on, the next
//! weather that is set brings the lights in line with the sun.

/// Frames a client key may keep an update pending before it is dropped.
pub const STALE_CLIENT_FRAMES: u64 = 100;

use crate::msg::*;
use crate::odr::Lamp;
use rmpv::Value;
use std::collections::{BTreeMap, HashMap};

/// `carla::rpc::LightState::LightGroup`.
pub const GROUP_NONE: u8 = 0;
pub const GROUP_VEHICLE: u8 = 1;
pub const GROUP_STREET: u8 = 2;
pub const GROUP_BUILDING: u8 = 3;
pub const GROUP_OTHER: u8 = 4;

/// The colour of a street lamp (sodium-ish warm white), as `rpc::Color`.
pub const STREET_COLOR: [u8; 3] = [255, 214, 170];
/// The colour of a building's light.
pub const BUILDING_COLOR: [u8; 3] = [255, 232, 200];
/// Intensity of a street lamp and of a building light (CARLA's unit, which
/// its lights carry as Unreal's; nothing in mini-carla renders it).
pub const STREET_INTENSITY: f32 = 8000.0;
pub const BUILDING_INTENSITY: f32 = 2000.0;

/// A scene light: `carla::rpc::LightState`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneLight {
    pub id: u32,
    pub location: Vec3,
    pub intensity: f32,
    pub group: u8,
    pub color: [u8; 3],
    pub on: bool,
}

impl SceneLight {
    /// `MSGPACK_DEFINE_ARRAY(_id, _location, _intensity, _group, _color, _active)`,
    /// `rpc::Color` being `[r, g, b]`.
    pub fn to_value(&self) -> Value {
        Value::Array(vec![
            u(self.id as u64),
            self.location.to_value(),
            f(self.intensity),
            u(self.group as u64),
            Value::Array(self.color.iter().map(|c| u(*c as u64)).collect()),
            b(self.on),
        ])
    }

    pub fn from_value(v: &Value) -> Result<Self, String> {
        let a = arr(v, 6)?;
        let c = arr(&a[4], 3)?;
        let byte = |x: &Value| as_u64(x).map(|x| x.min(255) as u8);
        Ok(SceneLight {
            id: as_u64(&a[0])? as u32,
            location: Vec3::from_value(&a[1])?,
            intensity: as_f32(&a[2])?,
            group: as_u64(&a[3])? as u8,
            color: [byte(&c[0])?, byte(&c[1])?, byte(&c[2])?],
            on: as_bool(&a[5])?,
        })
    }

    /// Whether the day/night cycle switches it.
    fn follows_the_sun(&self) -> bool {
        self.group == GROUP_STREET || self.group == GROUP_BUILDING
    }
}

/// Whether it is night for the day/night cycle: the sun below the horizon.
pub fn is_night(sun_altitude_angle: f32) -> bool {
    sun_altitude_angle < 0.0
}

/// The scene lights of the current map, and the day/night cycle.
#[derive(Clone, Debug)]
pub struct Lights {
    pub lights: BTreeMap<u32, SceneLight>,
    /// Per client key: the frame since which it has had an update to
    /// fetch, if it has one.
    clients: HashMap<String, Option<u64>>,
    /// The current frame (`tick`).
    frame: u64,
    pub day_night_cycle: bool,
    /// Night as the cycle last switched the lights for it.
    pub night: bool,
}

impl Default for Lights {
    fn default() -> Self {
        Lights {
            lights: BTreeMap::new(),
            clients: HashMap::new(),
            frame: 0,
            day_night_cycle: true,
            night: false,
        }
    }
}

impl Lights {
    /// The lights of a map that was just loaded, ids from 1 in the map's
    /// order, on at night (`sun_altitude_angle`): a fresh level's, with the
    /// day/night cycle on and no client keys.
    pub fn load(&mut self, lamps: &[Lamp], sun_altitude_angle: f32) {
        self.day_night_cycle = true;
        self.clients.clear();
        self.night = is_night(sun_altitude_angle);
        let on = self.night;
        self.lights = lamps
            .iter()
            .enumerate()
            .map(|(k, l)| {
                let (x, y, z) = l.position;
                let (group, color, intensity) = if l.building {
                    (GROUP_BUILDING, BUILDING_COLOR, BUILDING_INTENSITY)
                } else {
                    (GROUP_STREET, STREET_COLOR, STREET_INTENSITY)
                };
                let id = k as u32 + 1;
                let light = SceneLight {
                    id,
                    location: Vec3::new(x as f32, y as f32, z as f32),
                    intensity,
                    group,
                    color,
                    on,
                };
                (id, light)
            })
            .collect();
    }

    /// `UCarlaLightSubsystem::GetLights`: every light but the vehicles',
    /// and `client` up to date.
    pub fn query(&mut self, client: &str) -> Vec<SceneLight> {
        self.clients.insert(client.to_string(), None);
        self.lights
            .values()
            .filter(|l| l.group != GROUP_VEHICLE)
            .copied()
            .collect()
    }

    /// `UCarlaLightSubsystem::SetLights`: each known light takes the
    /// intensity, colour, group and on/off sent (its location stays); the
    /// other clients have an update pending, unless `discard_client`. The
    /// lights that changed.
    pub fn update(
        &mut self,
        client: &str,
        states: &[SceneLight],
        discard_client: bool,
    ) -> Vec<SceneLight> {
        let mut changed = Vec::new();
        for s in states {
            if let Some(l) = self.lights.get_mut(&s.id) {
                let new = SceneLight {
                    location: l.location,
                    ..*s
                };
                if new != *l {
                    *l = new;
                    changed.push(new);
                }
            }
        }
        if !discard_client {
            self.mark_dirty(Some(client));
        }
        changed
    }

    /// `update_day_night_cycle`.
    pub fn set_day_night_cycle(&mut self, active: bool) {
        self.day_night_cycle = active;
    }

    /// The weather was set: with the cycle on, the street and building
    /// lights switch on when night falls and off at daybreak. The lights
    /// that changed.
    pub fn weather_changed(&mut self, sun_altitude_angle: f32) -> Vec<SceneLight> {
        let night = is_night(sun_altitude_angle);
        if !self.day_night_cycle || night == self.night {
            return Vec::new();
        }
        self.night = night;
        let mut changed = Vec::new();
        for l in self.lights.values_mut() {
            if l.follows_the_sun() && l.on != night {
                l.on = night;
                changed.push(*l);
            }
        }
        if !changed.is_empty() {
            self.mark_dirty(None);
        }
        changed
    }

    /// Whether some client has an update to fetch (`PendingLightUpdate`).
    pub fn update_pending(&self) -> bool {
        self.clients.values().any(|since| since.is_some())
    }

    /// A new frame: keys that have kept an update pending for
    /// [`STALE_CLIENT_FRAMES`] are dropped.
    pub fn tick(&mut self, frame: u64) {
        self.frame = frame;
        self.clients
            .retain(|_, since| since.is_none_or(|f| frame.saturating_sub(f) < STALE_CLIENT_FRAMES));
    }

    /// Every client key but `except` has an update pending.
    fn mark_dirty(&mut self, except: Option<&str>) {
        let frame = self.frame;
        for (k, since) in self.clients.iter_mut() {
            if Some(k.as_str()) != except && since.is_none() {
                *since = Some(frame);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lamps() -> Vec<Lamp> {
        vec![
            Lamp {
                position: (1.0, 2.0, 6.0),
                building: false,
            },
            Lamp {
                position: (10.0, 2.0, 3.0),
                building: true,
            },
        ]
    }

    #[test]
    fn light_state_round_trips_in_carla_layout() {
        let l = SceneLight {
            id: 7,
            location: Vec3::new(1.0, -2.0, 6.0),
            intensity: 1234.0,
            group: GROUP_STREET,
            color: [255, 10, 0],
            on: true,
        };
        let v = l.to_value();
        let a = arr(&v, 6).unwrap();
        assert_eq!(as_u64(&a[0]).unwrap(), 7);
        assert_eq!(Vec3::from_value(&a[1]).unwrap(), l.location);
        assert_eq!(as_f32(&a[2]).unwrap(), 1234.0);
        assert_eq!(as_u64(&a[3]).unwrap(), GROUP_STREET as u64);
        assert_eq!(arr(&a[4], 3).unwrap().len(), 3);
        assert!(as_bool(&a[5]).unwrap());
        assert_eq!(SceneLight::from_value(&v).unwrap(), l);
    }

    #[test]
    fn day_night_cycle_switches_street_and_building_lights() {
        let mut l = Lights::default();
        l.load(&lamps(), 45.0);
        assert!(l.lights.values().all(|x| !x.on));
        assert_eq!(l.weather_changed(-10.0).len(), 2);
        assert!(l.lights.values().all(|x| x.on));
        // Still night: nothing switches again.
        assert!(l.weather_changed(-20.0).is_empty());
        assert_eq!(l.weather_changed(0.0).len(), 2);
        assert!(l.lights.values().all(|x| !x.on));
        // Off: the sun no longer switches them.
        l.set_day_night_cycle(false);
        assert!(l.weather_changed(-30.0).is_empty());
        assert!(l.lights.values().all(|x| !x.on));
        // Back on: the next weather brings them in line with the sun.
        l.set_day_night_cycle(true);
        assert_eq!(l.weather_changed(-30.0).len(), 2);
        assert!(l.lights.values().all(|x| x.on));
    }

    #[test]
    fn a_map_loaded_at_night_has_its_lights_on() {
        let mut l = Lights::default();
        l.load(&lamps(), -5.0);
        assert!(l.lights.values().all(|x| x.on));
    }

    /// A loaded map is a fresh CARLA level: the cycle is on again, whatever
    /// a client made of it on the previous map.
    #[test]
    fn loading_a_map_turns_the_cycle_back_on() {
        let fresh = {
            let mut l = Lights::default();
            l.load(&lamps(), -5.0);
            l
        };
        let mut l = Lights::default();
        l.load(&lamps(), 45.0);
        l.set_day_night_cycle(false);
        l.load(&lamps(), -5.0);
        assert!(l.day_night_cycle);
        assert_eq!(l.lights, fresh.lights);
        assert_eq!(l.night, fresh.night);

        // Off, a new map by day, then night falls: the lights come on.
        l.set_day_night_cycle(false);
        l.load(&lamps(), 45.0);
        assert!(l.lights.values().all(|x| !x.on));
        assert_eq!(l.weather_changed(-20.0).len(), 2);
        assert!(l.lights.values().all(|x| x.on));
    }

    #[test]
    fn loading_a_map_forgets_the_clients() {
        let mut l = Lights::default();
        l.load(&lamps(), 45.0);
        l.query("a");
        l.query("b");
        let s = SceneLight {
            on: true,
            ..l.lights[&1]
        };
        l.update("a", &[s], false);
        assert!(l.update_pending());
        l.load(&lamps(), 45.0);
        assert!(!l.update_pending());
        // A key the new map has not seen is not told.
        l.weather_changed(-10.0);
        assert!(!l.update_pending());
        l.query("a");
        l.weather_changed(10.0);
        assert!(l.update_pending());
    }

    /// A key that never comes back for its update stops holding the flag up.
    #[test]
    fn a_client_that_has_gone_is_dropped() {
        let mut l = Lights::default();
        l.load(&lamps(), 45.0);
        l.tick(1);
        l.query("gone");
        l.query("live");
        l.weather_changed(-10.0);
        assert!(l.update_pending());
        for frame in 2..(1 + STALE_CLIENT_FRAMES) {
            l.tick(frame);
            l.query("live");
            assert!(l.update_pending(), "frame {frame}");
        }
        l.tick(1 + STALE_CLIENT_FRAMES);
        assert!(!l.update_pending());
        // It is a key again once it queries.
        l.query("gone");
        l.weather_changed(10.0);
        assert!(l.update_pending());
    }

    #[test]
    fn other_clients_are_told_of_a_change() {
        let mut l = Lights::default();
        l.load(&lamps(), 45.0);
        assert!(!l.update_pending());
        assert_eq!(l.query("a").len(), 2);
        l.query("b");
        assert!(!l.update_pending());
        let mut s = l.lights[&1];
        s.on = true;
        s.intensity = 5.0;
        s.location = Vec3::new(99.0, 99.0, 99.0);
        assert_eq!(l.update("a", &[s], false).len(), 1);
        assert_eq!(l.lights[&1].location, Vec3::new(1.0, 2.0, 6.0));
        assert!(l.lights[&1].on && l.lights[&1].intensity == 5.0);
        assert!(l.update_pending());
        l.query("b");
        assert!(!l.update_pending());
        // discard_client: nobody is told.
        s.on = false;
        l.update("a", &[s], true);
        assert!(!l.update_pending());
        assert!(!l.lights[&1].on);
        // A light that does not exist is ignored.
        s.id = 1000;
        assert!(l.update("a", &[s], false).is_empty());
    }

    #[test]
    fn vehicle_lights_are_not_queried() {
        let mut l = Lights::default();
        l.load(&lamps(), 45.0);
        let mut s = l.lights[&2];
        s.group = GROUP_VEHICLE;
        l.update("a", &[s], false);
        assert_eq!(l.query("a").len(), 1);
    }
}
