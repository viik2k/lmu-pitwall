use std::collections::VecDeque;

const MAX_SAMPLES: usize = 10;        // rolling window size for fuel and lap time samples
const PIT_FUEL_THRESHOLD: f64 = 5.0; // litres — fuel increase above this = pit stop
const PIT_FLASH_TICKS: u32 = 90;     // ~3 seconds at 30 Hz
const MAX_VALID_FUEL: f64 = 1000.0;  // no race car has > 1000 L tank
const MAX_VALID_LAP: i32 = 9_999;    // safety cap for mTotalLaps sentinel values
const MAX_VALID_CONSUMPTION: f64 = 100.0; // L/lap upper limit

// --- Outlier rejection (MAD — median absolute deviation) ---
const MAD_SCALE: f64 = 1.4826;         // MAD → σ for a normal distribution
const MAD_SIGMAS: f64 = 3.0;           // reject beyond 3σ
const MAD_FLOOR_FRACTION: f64 = 0.25;  // never reject within 25% of the median
const MIN_MAD_SAMPLES: usize = 4;      // below this a MAD is just noise

#[derive(Debug, Clone)]
pub struct FuelSnapshot {
    pub avg_consumption: f64,   // L/lap rolling median; 0.0 = no valid data yet
    pub sample_count: u32,      // number of fuel-consumption samples collected
    pub laps_remaining: f64,    // current_fuel / avg; Infinity if avg = 0
    pub stint_number: u32,      // 1-based, increments on each pit stop
    pub stint_laps: u32,        // laps completed in current stint (including outlap)
    pub stint_consumption: f64, // total fuel used since stint start
    pub recommended: f64,       // kept for protocol compatibility; always 0.0
    pub pit_detected: bool,     // true for ~3 s after a pit stop is detected
    pub avg_lap_time: f64,      // rolling median lap time (s); 0.0 = no valid data yet
    pub lap_time_count: u32,    // number of lap-time samples collected
}

impl Default for FuelSnapshot {
    fn default() -> Self {
        Self {
            avg_consumption: 0.0,
            sample_count: 0,
            laps_remaining: f64::INFINITY,
            stint_number: 1,
            stint_laps: 0,
            stint_consumption: 0.0,
            recommended: 0.0,
            pit_detected: false,
            avg_lap_time: 0.0,
            lap_time_count: 0,
        }
    }
}

pub struct FuelTracker {
    lap_fuel_samples: VecDeque<f64>,  // rolling per-lap consumption
    lap_time_samples: VecDeque<f64>,  // rolling per-lap times (seconds)
    fuel_at_lap_start: Option<f64>,   // fuel when current lap began
    prev_fuel: Option<f64>,           // fuel from previous valid tick (for pit detection)
    last_lap_number: i32,             // mTotalLaps on previous tick; -1 = uninitialised

    last_pitstops: i32,               // mNumPitstops on previous tick; -1 = uninitialised

    stint_number: u32,
    stint_start_lap: i32,
    stint_start_fuel: f64,
    stint_laps: u32,
    stint_started_on: i32,            // lap the current stint began on; -1 = none yet
    pit_flash_ticks: u32,             // counts down; pit_detected = true while > 0

    // Latched for the duration of one lap, consumed at the next lap transition.
    // A lap that touched the pit lane or ran under a full-course yellow burns
    // nothing like a racing lap and must not enter the averages.
    pit_this_lap: bool,
    yellow_this_lap: bool,
}

impl FuelTracker {
    pub fn new() -> Self {
        Self {
            lap_fuel_samples: VecDeque::with_capacity(MAX_SAMPLES),
            lap_time_samples: VecDeque::with_capacity(MAX_SAMPLES),
            fuel_at_lap_start: None,
            prev_fuel: None,
            last_lap_number: -1,
            last_pitstops: -1,
            stint_number: 1,
            stint_start_lap: 0,
            stint_start_fuel: 0.0,
            stint_laps: 0,
            stint_started_on: -1,
            pit_flash_ticks: 0,
            pit_this_lap: false,
            yellow_this_lap: false,
        }
    }

    /// Called every telemetry tick.
    ///
    /// * `current_fuel`          — mFuel for the player vehicle (litres)
    /// * `current_lap`           — mTotalLaps for the player vehicle (completed laps)
    /// * `in_pits`               — mInPits from scoring
    /// * `pitstops`              — mNumPitstops from scoring; the game's own stop counter
    /// * `under_yellow`          — mUnderYellow from scoring (full-course yellow)
    /// * `session_laps_remaining`— laps left; ≤ 0 = time-based / unknown
    /// * `last_lap_time`         — mLastLapTime from scoring (seconds); ≤ 0 = invalid
    // Every argument is one scalar read straight off the player's scoring row.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        current_fuel: f64,
        current_lap: i32,
        in_pits: bool,
        pitstops: i32,
        under_yellow: bool,
        session_laps_remaining: i32,
        last_lap_time: f64,
    ) -> FuelSnapshot {
        // Always count down pit-flash independently of input validity
        if self.pit_flash_ticks > 0 {
            self.pit_flash_ticks -= 1;
        }

        // --- Input validation: reject sentinel / garbage values ---
        // mTotalLaps is i16 → max 32767; mFuel should never be negative or huge
        let fuel_valid = current_fuel >= 0.0 && current_fuel <= MAX_VALID_FUEL;
        let lap_valid  = current_lap >= 0 && current_lap <= MAX_VALID_LAP;

        if !fuel_valid || !lap_valid {
            // Return snapshot based on last known good state without updating it
            let display_fuel = self.prev_fuel.unwrap_or(0.0);
            return self.build_snapshot(display_fuel);
        }

        // Latch the two "this lap was not a racing lap" signals.  Both are
        // momentary — mInPits is only true while in the lane, mUnderYellow only
        // while the FCY is out — so a tick-by-tick read would miss the lap they
        // belong to.  The next lap transition consumes and clears them.
        self.pit_this_lap    |= in_pits;
        self.yellow_this_lap |= under_yellow;

        // --- Pit stop detection ---
        // The game counts its own stops (mNumPitstops), so ask it rather than
        // inferring one from a fuel spike.  The spike test stays as a fallback
        // for a refuel the counter has not registered yet, but on its own it is
        // blind to a tyre-only stop, a drive-through, or a penalty stop — none
        // of which add fuel, all of which end the stint.
        let counter_moved = self.last_pitstops >= 0 && pitstops > self.last_pitstops;
        let fuel_spike = self
            .prev_fuel
            .is_some_and(|prev| in_pits && current_fuel > prev + PIT_FUEL_THRESHOLD);
        // Both signals fire during the same stop, a few ticks apart (the counter
        // moves, then the tank fills).  One stint per lap keeps that as one stop.
        if (counter_moved || fuel_spike) && self.stint_started_on != current_lap {
            self.stint_number    += 1;
            self.stint_start_lap  = current_lap;
            self.stint_start_fuel = current_fuel;
            self.stint_laps       = 0;
            self.stint_started_on = current_lap;
            self.fuel_at_lap_start = Some(current_fuel);
            self.pit_flash_ticks   = PIT_FLASH_TICKS;
            // Deliberately NOT clearing the sample windows.  The laps before the
            // stop were ordinary racing laps and still describe this car; the
            // in-lap and out-lap are excluded individually below.  Clearing here
            // used to leave the whole stop-to-stop period after every stop
            // running on a one- or two-lap average.
        } else if fuel_spike {
            // Same stop, later tick: the tank filled after the counter moved.
            // Re-baseline so the refuelled lap does not read as consumption.
            self.stint_start_fuel  = current_fuel;
            self.fuel_at_lap_start = Some(current_fuel);
        }
        self.prev_fuel     = Some(current_fuel);
        self.last_pitstops = pitstops;

        // --- Session restart detection ---
        // A restart of the same session keeps the same session key, so the outer
        // session-change guard in main.rs does not fire.  The reliable signal is
        // mTotalLaps dropping back below the last recorded lap number.  When that
        // happens, discard all stale samples and re-initialise from scratch.
        if self.last_lap_number >= 0 && current_lap < self.last_lap_number {
            self.lap_fuel_samples.clear();
            self.lap_time_samples.clear();
            self.fuel_at_lap_start = None;
            self.prev_fuel         = Some(current_fuel);
            self.last_lap_number   = -1;
            self.last_pitstops     = pitstops;
            self.stint_number      = 1;
            self.stint_start_lap   = current_lap;
            self.stint_start_fuel  = current_fuel;
            self.stint_laps        = 0;
            self.stint_started_on  = -1;
            self.pit_flash_ticks   = 0;
            self.pit_this_lap      = in_pits;
            self.yellow_this_lap   = under_yellow;
        }

        // --- First valid update: initialise tracker state ---
        if self.last_lap_number < 0 {
            self.last_lap_number   = current_lap;
            self.fuel_at_lap_start = Some(current_fuel);
            self.stint_start_fuel  = current_fuel;
            self.stint_start_lap   = current_lap;
        }

        // --- Lap transition ---
        if current_lap > self.last_lap_number {
            // Skip the first lap of each stint (outlap / formation lap).
            // self.stint_laps holds the count BEFORE this transition, so
            // 0 means the outlap just finished → skip its data.
            // For stint_laps >= 1, the lap that just finished is a real racing lap → record.
            //
            // The two latches cover what stint_laps cannot see: the in-lap (the
            // stint counter has not moved yet when it crosses the line) and any
            // lap neutralised by a full-course yellow.
            let racing_lap = self.stint_laps >= 1 && !self.pit_this_lap && !self.yellow_this_lap;
            if racing_lap {
                // Fuel consumption sample
                if let Some(lap_start_fuel) = self.fuel_at_lap_start {
                    let consumed = lap_start_fuel - current_fuel;
                    if consumed > 0.0 && consumed < MAX_VALID_CONSUMPTION {
                        if self.lap_fuel_samples.len() >= MAX_SAMPLES {
                            self.lap_fuel_samples.pop_front();
                        }
                        self.lap_fuel_samples.push_back(consumed);
                    }
                }
                // Lap time sample
                if last_lap_time > 10.0 && last_lap_time < 600.0 {
                    if self.lap_time_samples.len() >= MAX_SAMPLES {
                        self.lap_time_samples.pop_front();
                    }
                    self.lap_time_samples.push_back(last_lap_time);
                }
            }

            self.last_lap_number   = current_lap;
            self.fuel_at_lap_start = Some(current_fuel);
            self.stint_laps = (current_lap - self.stint_start_lap).max(0) as u32;
            // Start the new lap from this tick's state, not from a clean slate:
            // the out-lap really does begin in the pit lane.
            self.pit_this_lap    = in_pits;
            self.yellow_this_lap = under_yellow;
        }

        // Suppress unused warning — session_laps_remaining kept for potential future use
        let _ = session_laps_remaining;

        self.build_snapshot(current_fuel)
    }

    fn build_snapshot(&self, current_fuel: f64) -> FuelSnapshot {
        let avg = robust_median(&self.lap_fuel_samples);
        let laps_remaining = if avg > 0.0 {
            current_fuel / avg
        } else {
            f64::INFINITY
        };
        let stint_consumption = (self.stint_start_fuel - current_fuel).max(0.0);
        let avg_lap_time = robust_median(&self.lap_time_samples);

        FuelSnapshot {
            avg_consumption:  avg,
            sample_count:     self.lap_fuel_samples.len() as u32,
            laps_remaining,
            stint_number:     self.stint_number,
            stint_laps:       self.stint_laps,
            stint_consumption,
            recommended:      0.0,
            pit_detected:     self.pit_flash_ticks > 0,
            avg_lap_time,
            lap_time_count:   self.lap_time_samples.len() as u32,
        }
    }
}

/// Median of the samples that survive a MAD (median absolute deviation) test.
///
/// A sample is rejected when it deviates from the median by more than
/// `max(3 × 1.4826 × MAD, 25% of the median)`.
///
/// The 25% floor is the part that is easy to delete and expensive to lose: a
/// tight stint has a near-zero MAD, so the 3σ term alone collapses to almost
/// nothing and starts throwing away laps that are merely a little slower than
/// the rest.  A deliberate fuel-save runs roughly 18% under normal consumption
/// — inside the floor, so it survives — while a neutralised or aborted lap sits
/// far outside it.  Filtering out a fuel-save is exactly wrong: it is real data,
/// and it arrives at the moment the number matters most.
///
/// Below `MIN_MAD_SAMPLES` a MAD is just noise, so the plain median stands.
fn robust_median(samples: &VecDeque<f64>) -> f64 {
    let med = median(samples);
    if samples.len() < MIN_MAD_SAMPLES || med <= 0.0 {
        return med;
    }

    let deviations: VecDeque<f64> = samples.iter().map(|v| (v - med).abs()).collect();
    let threshold = (MAD_SIGMAS * MAD_SCALE * median(&deviations)).max(MAD_FLOOR_FRACTION * med);

    let clean: VecDeque<f64> = samples
        .iter()
        .copied()
        .filter(|v| (v - med).abs() <= threshold)
        .collect();

    // The samples nearest the median always survive, so this is belt and braces.
    if clean.is_empty() { med } else { median(&clean) }
}

fn median(samples: &VecDeque<f64>) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = samples.iter().copied().collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL_TANK: f64 = 100.0;
    const NORMAL_LAP_S: f64 = 90.0;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    /// One completed lap of tick input, described the way a race engineer would.
    struct Lap {
        used: f64,              // litres burned over the lap
        lap_time: f64,          // mLastLapTime reported at the line
        in_pits: bool,          // the car visited the pit lane on this lap
        refuel_to: Option<f64>, // tank level after the stop; None = no fuel taken
        under_yellow: bool,
    }

    impl Lap {
        fn new(used: f64) -> Self {
            Lap { used, lap_time: NORMAL_LAP_S, in_pits: false, refuel_to: None, under_yellow: false }
        }
        fn in_pits(mut self) -> Self {
            self.in_pits = true;
            self
        }
        fn refuel_to(mut self, litres: f64) -> Self {
            self.refuel_to = Some(litres);
            self
        }
        fn under_yellow(mut self) -> Self {
            self.under_yellow = true;
            self
        }
        fn lap_time(mut self, secs: f64) -> Self {
            self.lap_time = secs;
            self
        }
    }

    /// Drives `tracker` through `laps` from a full tank, one entry per lap.
    ///
    /// Each lap is at least two ticks — mid-lap, then the line crossing that
    /// increments mTotalLaps — because the momentary signals (mInPits,
    /// mUnderYellow) have to be seen *during* a lap to be attributed to it.
    /// A pit lap adds the stop itself, which happens after the line: the game's
    /// counter moves first and the tank fills a few ticks later, which is the
    /// sequence the tracker has to survive without counting two stops.
    fn drive(tracker: &mut FuelTracker, laps: &[Lap]) -> FuelSnapshot {
        let mut fuel = FULL_TANK;
        let mut pitstops = 0;
        let mut snap = tracker.update(fuel, 0, false, pitstops, false, -1, -1.0);

        for (i, lap) in laps.iter().enumerate() {
            let n = i as i32 + 1;

            fuel -= lap.used;
            // Mid-lap. The yellow is modelled as lifted before the line, so it
            // neutralises this lap only — a yellow still flying at the crossing
            // legitimately carries into the next lap, which is its own case.
            let _ = tracker.update(fuel, n - 1, lap.in_pits, pitstops, lap.under_yellow, -1, -1.0);
            // The line. An in-lap crosses it inside the pit lane, so mInPits is
            // still set here.
            snap = tracker.update(fuel, n, lap.in_pits, pitstops, false, -1, lap.lap_time);

            if lap.in_pits {
                pitstops += 1;
                snap = tracker.update(fuel, n, true, pitstops, false, -1, lap.lap_time);
                if let Some(after) = lap.refuel_to {
                    fuel = after;
                    snap = tracker.update(fuel, n, true, pitstops, false, -1, lap.lap_time);
                }
            }
        }
        snap
    }

    fn run(laps: &[Lap]) -> FuelSnapshot {
        drive(&mut FuelTracker::new(), laps)
    }

    #[test]
    fn the_outlap_of_a_stint_is_never_sampled() {
        // The outlap leaves the pits on a cold car and burns nothing like a
        // racing lap — 10 L against the 3 L that follows it.
        let snap = run(&[Lap::new(10.0), Lap::new(3.0)]);

        assert_eq!(snap.sample_count, 1);
        assert!(approx(snap.avg_consumption, 3.0), "got {}", snap.avg_consumption);
    }

    #[test]
    fn a_steady_stint_medians_to_its_true_consumption() {
        let snap = run(&[
            Lap::new(3.0), // outlap
            Lap::new(3.0),
            Lap::new(3.0),
            Lap::new(3.0),
            Lap::new(3.0),
            Lap::new(3.0),
        ]);

        assert_eq!(snap.sample_count, 5);
        assert!(approx(snap.avg_consumption, 3.0), "got {}", snap.avg_consumption);
        assert!(approx(snap.avg_lap_time, NORMAL_LAP_S), "got {}", snap.avg_lap_time);
        assert_eq!(snap.stint_number, 1);
    }

    #[test]
    fn a_tyre_only_stop_still_starts_a_new_stint() {
        // Regression: the stint used to be inferred from a fuel spike, so a stop
        // that took no fuel was invisible. The in-lap and the out-lap then both
        // entered the average as ordinary racing laps.
        let snap = run(&[
            Lap::new(3.0), // outlap
            Lap::new(3.0),
            Lap::new(3.0),
            Lap::new(3.0).in_pits(), // in-lap — tyres only, tank untouched
            Lap::new(3.0),           // out-lap
            Lap::new(3.0),
            Lap::new(3.0),
        ]);

        assert_eq!(snap.stint_number, 2, "the game's stop counter moved");
        // Two laps before the stop, two after — the in-lap and out-lap are out.
        assert_eq!(snap.sample_count, 4);
        assert_eq!(snap.stint_laps, 3);
    }

    #[test]
    fn a_refuelling_stop_keeps_the_laps_from_the_previous_stint() {
        // Regression: every stop used to wipe the sample window, leaving the
        // rest of the race running on a one- or two-lap average.
        let snap = run(&[
            Lap::new(3.0), // outlap
            Lap::new(3.0),
            Lap::new(3.0),
            Lap::new(3.0).in_pits().refuel_to(FULL_TANK),
            Lap::new(3.0), // out-lap
            Lap::new(3.0),
            Lap::new(3.0),
        ]);

        assert_eq!(snap.stint_number, 2, "one stop, counted once");
        assert_eq!(snap.sample_count, 4, "the pre-stop laps still describe this car");
        assert!(approx(snap.avg_consumption, 3.0), "got {}", snap.avg_consumption);
    }

    #[test]
    fn a_lap_run_under_yellow_is_not_sampled() {
        let snap = run(&[
            Lap::new(3.0), // outlap
            Lap::new(3.0),
            Lap::new(3.0),
            Lap::new(1.0).under_yellow().lap_time(140.0),
            Lap::new(3.0),
            Lap::new(3.0),
        ]);

        assert_eq!(snap.sample_count, 4);
        assert_eq!(snap.lap_time_count, 4);
        assert!(approx(snap.avg_consumption, 3.0), "got {}", snap.avg_consumption);
        assert!(approx(snap.avg_lap_time, NORMAL_LAP_S), "got {}", snap.avg_lap_time);
    }

    #[test]
    fn a_lap_far_below_the_median_is_excluded_from_the_average() {
        // Four samples: 2.9, 3.0, 3.1 and one aborted lap at 0.6. The plain
        // median of an even sample set is dragged to 2.95 by the anomaly.
        let snap = run(&[
            Lap::new(3.0), // outlap
            Lap::new(2.9),
            Lap::new(3.0),
            Lap::new(3.1),
            Lap::new(0.6),
        ]);

        assert_eq!(snap.sample_count, 4, "the anomaly is still a recorded lap");
        assert!(approx(snap.avg_consumption, 3.0), "got {}", snap.avg_consumption);
    }

    #[test]
    fn a_deliberate_fuel_save_is_kept() {
        // 2.46 L is 18% under the 3.0 L norm — a driver lifting and coasting,
        // not an anomaly. The 25% floor in robust_median is what saves it; on
        // the 3σ term alone (0.44 L here) this lap would be thrown away.
        let snap = run(&[
            Lap::new(3.0), // outlap
            Lap::new(2.9),
            Lap::new(3.0),
            Lap::new(3.1),
            Lap::new(2.46),
        ]);

        assert_eq!(snap.sample_count, 4);
        assert!(approx(snap.avg_consumption, 2.95), "got {}", snap.avg_consumption);
    }

    #[test]
    fn a_mad_filter_needs_four_samples_before_it_rejects_anything() {
        // Three samples: too few to tell an anomaly from the spread, so the
        // median sits on the anomaly's side and stays there.
        let short: VecDeque<f64> = [0.6, 2.9, 3.0].into_iter().collect();
        assert!(approx(robust_median(&short), 2.9));

        // A fourth is enough to judge it, and it drops out.
        let long: VecDeque<f64> = [0.6, 2.9, 3.0, 3.1].into_iter().collect();
        assert!(approx(robust_median(&long), 3.0));
    }

    #[test]
    fn a_session_restart_resets_the_tracker() {
        let mut tracker = FuelTracker::new();
        let before = drive(&mut tracker, &[Lap::new(3.0), Lap::new(3.0), Lap::new(3.0)]);
        assert_eq!(before.sample_count, 2);

        // mTotalLaps drops back: the session was restarted under us.
        let after = tracker.update(FULL_TANK, 0, false, 0, false, -1, -1.0);

        assert_eq!(after.sample_count, 0);
        assert_eq!(after.lap_time_count, 0);
        assert_eq!(after.stint_number, 1);
    }

    #[test]
    fn sentinel_input_returns_the_last_good_snapshot() {
        let mut tracker = FuelTracker::new();
        let good = drive(&mut tracker, &[Lap::new(3.0), Lap::new(3.0), Lap::new(3.0)]);
        assert_eq!(good.sample_count, 2);

        for (fuel, lap) in [(-1.0, 3), (5_000.0, 3), (50.0, -2), (50.0, 99_999)] {
            let bad = tracker.update(fuel, lap, false, 0, false, -1, -1.0);
            assert_eq!(bad.sample_count, good.sample_count, "fuel {fuel} lap {lap}");
            assert!(approx(bad.avg_consumption, good.avg_consumption), "fuel {fuel} lap {lap}");
        }

        // State survived intact: the next real lap is still recorded.
        let recovered = tracker.update(FULL_TANK - 12.0, 4, false, 0, false, -1, NORMAL_LAP_S);
        assert_eq!(recovered.sample_count, 3);
        assert!(approx(recovered.avg_consumption, 3.0), "got {}", recovered.avg_consumption);
    }
}
