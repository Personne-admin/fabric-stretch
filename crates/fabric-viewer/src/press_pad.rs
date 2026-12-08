//! Sheet pressed into a soft pad.
//!
//! The pad is a frictionless Winkler foundation: it pushes back with a pressure
//! `stiffness * indentation` and takes no shear. Under a line tension `N` the sheet then
//! settles into `w(y) = depth * sinh(y / ell) / sinh(b / ell)` on each side of the bar, with
//! the decay length `ell = sqrt(N / stiffness)`. A large `ell` gives the two straight planes
//! of a sheet hanging in air.
//!
//! Lengths are fractions of the clamp span, as in [`crate::press_geometry`].

/// Segments per side of the bar in [`PadProfile::nodes`]; also the index of the bar node.
pub const SEGMENTS: usize = 24;

/// `sinh(a) / sinh(b)` for `0 <= a <= b`, without overflow.
fn sinh_ratio(a: f64, b: f64) -> f64 {
    (a - b).exp() * (-(-2.0 * a).exp_m1()) / (-(-2.0 * b).exp_m1())
}

/// `cosh(a) / sinh(b)` for `0 <= a <= b`, without overflow.
fn cosh_over_sinh(a: f64, b: f64) -> f64 {
    (a - b).exp() * (1.0 + (-2.0 * a).exp()) / (-(-2.0 * b).exp_m1())
}

fn coth(x: f64) -> f64 {
    1.0 / x.tanh()
}

/// Decay length as a fraction of the span.
///
/// `tension_n` acts over `clamp_width_m`; `stiffness_n_m3` is pad pressure per metre of
/// indentation.
pub fn decay_length(tension_n: f32, clamp_width_m: f32, stiffness_n_m3: f32, span_m: f32) -> f32 {
    let line_tension = f64::from(tension_n.max(0.0)) / f64::from(clamp_width_m);
    ((line_tension / f64::from(stiffness_n_m3)).sqrt() / f64::from(span_m)) as f32
}

/// One point of the profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PadNode {
    pub pull: f32,
    pub depth: f32,
    /// Position along the material length, 0 at the first clamp and 1 at the second.
    pub material_v: f32,
    /// Tilt about the across axis, with the sign of [`crate::press_geometry::PackageGeometry::tilt`].
    pub tilt: f32,
}

/// The profile of a sheet with the bar at `beta`, pushed `delta` deep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PadProfile {
    pub beta: f32,
    pub delta: f32,
    pub ell: f32,
    /// Arc length over the span.
    pub lambda: f32,
    /// Fraction of the material length left of the bar.
    pub v_bar: f32,
}

impl PadProfile {
    pub fn new(beta: f32, delta: f32, ell: f32) -> Self {
        let mut profile = Self {
            beta,
            delta,
            ell: ell.max(1.0e-4),
            lambda: 1.0,
            v_bar: beta,
        };
        let [left, right] = [0, 1].map(|side| profile.arc(side, 0.0, profile.side_length(side)));
        profile.lambda = (left + right) as f32;
        profile.v_bar = (left / (left + right)) as f32;
        profile
    }

    /// The profile whose arc length is `lambda`.
    pub fn for_stretch(beta: f32, lambda: f32, ell: f32) -> Self {
        // Straight planes are the shortest path to a given depth, so they bound it from above.
        let (mut lo, mut hi) = (0.0, lambda.max(1.0));
        for _ in 0..40 {
            let mid = (lo + hi) * 0.5;
            if Self::new(beta, mid, ell).lambda <= lambda {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Self::new(beta, lo, ell)
    }

    fn side_length(&self, side: usize) -> f64 {
        f64::from(if side == 0 {
            self.beta
        } else {
            1.0 - self.beta
        })
    }

    /// Depth and unsigned slope at distance `x` from the clamp of `side`.
    fn at(&self, side: usize, x: f64) -> (f64, f64) {
        let (ell, delta) = (f64::from(self.ell), f64::from(self.delta));
        let (a, b) = (x / ell, self.side_length(side) / ell);
        (delta * sinh_ratio(a, b), delta / ell * cosh_over_sinh(a, b))
    }

    /// Arc length between the distances `from` and `to` from the clamp of `side`.
    fn arc(&self, side: usize, from: f64, to: f64) -> f64 {
        // The slope changes over one decay length; Simpson needs a few steps per length.
        let steps = (((to - from) / f64::from(self.ell) * 4.0).ceil() as usize).clamp(4, 400) * 2;
        let h = (to - from) / steps as f64;
        let length = |x: f64| self.at(side, x).1.hypot(1.0);
        let inner: f64 = (1..steps)
            .map(|i| length(from + h * i as f64) * if i % 2 == 1 { 4.0 } else { 2.0 })
            .sum();
        (length(from) + inner + length(to)) * h / 3.0
    }

    /// Vertical force on the bar as a multiple of the sheet tension.
    pub fn bar_force_factor(&self) -> f32 {
        if self.delta <= 0.0 {
            return 0.0;
        }
        let ell = f64::from(self.ell);
        (f64::from(self.delta) / ell
            * (coth(f64::from(self.beta) / ell) + coth(f64::from(1.0 - self.beta) / ell)))
            as f32
    }

    /// Points from the first clamp to the second, denser near the bar. The bar is node
    /// [`SEGMENTS`].
    pub fn nodes(&self) -> Vec<PadNode> {
        let total = f64::from(self.lambda);
        let mut nodes = Vec::with_capacity(2 * SEGMENTS + 1);
        for side in 0..2 {
            let length = self.side_length(side);
            // Distance from the clamp of each node, clustered towards the bar.
            let distance = |i: usize| length * (1.0 - (1.0 - i as f64 / SEGMENTS as f64).powi(2));
            let mut arc = 0.0;
            let mut side_nodes = Vec::with_capacity(SEGMENTS + 1);
            for i in 0..=SEGMENTS {
                if i > 0 {
                    arc += self.arc(side, distance(i - 1), distance(i));
                }
                let (depth, slope) = self.at(side, distance(i));
                let (pull, material, tilt) = if side == 0 {
                    (distance(i), arc, slope.atan())
                } else {
                    (1.0 - distance(i), total - arc, -slope.atan())
                };
                side_nodes.push(PadNode {
                    pull: pull as f32,
                    depth: depth as f32,
                    material_v: (material / total) as f32,
                    tilt: tilt as f32,
                });
            }
            if side == 0 {
                nodes.extend(side_nodes);
            } else {
                // Skip the bar, which the first side already holds.
                nodes.extend(side_nodes.into_iter().rev().skip(1));
            }
        }
        nodes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(beta, delta, ell, left arc, right arc, bar force factor, depth at 0.1, depth at 0.9)`
    /// from the reference implementation of the model (`fabric_bar_renderer.py`, foam mode).
    type Case = (f32, f32, f32, f64, f64, f64, f64, f64);
    const REFERENCE: [Case; 4] = [
        (
            0.4,
            0.05,
            0.1,
            0.406_106_333_513_504_95,
            0.606_070_272_826_129_2,
            1.000_341_719_450_946,
            0.002_153_178_379_316_392,
            0.000_291_305_041_516_582_4,
        ),
        (
            0.5,
            0.12,
            0.03,
            0.565_474_759_505_341_9,
            0.565_474_759_505_341_8,
            8.000_000_000_000_053,
            1.941_042_766_428_211e-7,
            1.941_042_766_428_209_5e-7,
        ),
        (
            0.25,
            0.2,
            2.0,
            0.320_156_417_796_390_6,
            0.776_219_019_595_918_9,
            1.083_213_359_718_028_5,
            0.079_825_296_658_120_73,
            0.026_062_626_950_363_03,
        ),
        (
            0.7,
            0.01,
            0.005,
            0.703_774_270_454_345,
            0.303_774_280_771_225_9,
            4.0,
            7.667_648_073_722e-55,
            4.248_354_255_291_529e-20,
        ),
    ];

    #[test]
    fn the_profile_matches_the_reference_implementation() {
        for (beta, delta, ell, left, right, factor, near, far) in REFERENCE {
            let profile = PadProfile::new(beta, delta, ell);
            let case = format!("beta {beta}, delta {delta}, ell {ell}");
            assert!(
                (f64::from(profile.lambda) - (left + right)).abs() < 2.0e-6,
                "{case}"
            );
            assert!(
                (f64::from(profile.v_bar) - left / (left + right)).abs() < 2.0e-6,
                "{case}"
            );
            assert!(
                (f64::from(profile.bar_force_factor()) / factor - 1.0).abs() < 1.0e-5,
                "{case}"
            );
            assert!((profile.at(0, 0.1).0 - near).abs() < 1.0e-7, "{case}");
            assert!((profile.at(1, 0.1).0 - far).abs() < 1.0e-7, "{case}");
        }
    }

    #[test]
    fn a_long_decay_length_gives_the_two_planes_of_a_sheet_in_air() {
        let (beta, delta) = (0.3_f32, 0.15_f32);
        let profile = PadProfile::new(beta, delta, 1.0e3);
        let planes = beta.hypot(delta) + (1.0 - beta).hypot(delta);
        assert!((profile.lambda - planes).abs() < 1.0e-5);
        assert!((profile.v_bar - beta.hypot(delta) / planes).abs() < 1.0e-5);
        let middle = profile.nodes()[SEGMENTS / 2];
        assert!((middle.depth / middle.pull - delta / beta).abs() < 1.0e-4);
    }

    #[test]
    fn a_stiffer_pad_gives_a_shallower_dent_at_the_same_stretch() {
        let depths: Vec<f32> = [1.0, 0.3, 0.1, 0.03]
            .into_iter()
            .map(|ell| PadProfile::for_stretch(0.5, 1.05, ell).delta)
            .collect();
        assert!(depths.windows(2).all(|d| d[1] < d[0]), "{depths:?}");
        for ell in [1.0, 0.1] {
            let profile = PadProfile::for_stretch(0.4, 1.08, ell);
            assert!((profile.lambda - 1.08).abs() < 1.0e-5, "ell {ell}");
        }
    }

    #[test]
    fn nodes_run_from_clamp_to_clamp_through_the_bar() {
        let profile = PadProfile::new(0.4, 0.1, 0.08);
        let nodes = profile.nodes();
        assert_eq!(nodes.len(), 2 * SEGMENTS + 1);
        let (first, bar, last) = (nodes[0], nodes[SEGMENTS], nodes[2 * SEGMENTS]);
        assert_eq!((first.pull, first.depth, first.material_v), (0.0, 0.0, 0.0));
        assert!((bar.pull - 0.4).abs() < 1.0e-6 && (bar.depth - 0.1).abs() < 1.0e-6);
        assert!((bar.material_v - profile.v_bar).abs() < 1.0e-5);
        assert!((last.pull - 1.0).abs() < 1.0e-6 && last.depth.abs() < 1.0e-6);
        assert!((last.material_v - 1.0).abs() < 1.0e-5);
        assert!(nodes
            .windows(2)
            .all(|n| n[1].pull > n[0].pull && n[1].material_v > n[0].material_v));
        assert!(nodes[SEGMENTS - 1].tilt > 0.0 && nodes[SEGMENTS + 1].tilt < 0.0);
    }

    #[test]
    fn the_decay_length_follows_the_line_tension_and_the_stiffness() {
        // 20 N over 0.2 m is 100 N/m; with 1e4 N/m^3 the decay length is 0.1 m.
        let ell = decay_length(20.0, 0.2, 1.0e4, 0.5);
        assert!((ell - 0.2).abs() < 1.0e-6);
        assert_eq!(decay_length(-1.0, 0.2, 1.0e4, 0.5), 0.0);
    }
}
