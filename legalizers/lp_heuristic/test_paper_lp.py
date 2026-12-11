import unittest
from unittest.mock import patch

import numpy as np

from legalize import VARIANTS_DPS, legalize
from paper_lp import project_paper
from projections import BoundAnchor, solve_lp
from projections_dplus import _reference_targets


def instance(ll, size, fixed=(), canvas=(100, 100)):
    coords = np.asarray(ll, dtype=float)
    pinned = np.zeros(len(coords), dtype=bool)
    pinned[list(fixed)] = True
    return dict(raw_ll=coords, size=np.asarray(size, dtype=float), fixed=pinned, canvas=np.asarray(canvas))


class OrderedL1Test(unittest.TestCase):
    def test_bound_anchors_use_current_box_and_preserve_displacement_cap(self):
        # Net positive x slope exceeds the displacement weight. The symmetric
        # displacement cap limits the shift. Opposing y pulls add only a constant.
        refs = [BoundAnchor(0, 0, False, 2.5), BoundAnchor(0, 0, True, .5),
                BoundAnchor(0, 1, True, 3.), BoundAnchor(0, 1, False, 3.)]
        ll, info = solve_lp(
            np.array([[5., 5.]]), np.ones((1, 2)), np.array([0., 0., 10., 10.]),
            [False], [1.], lambda *args: 0., rel={}, fit=False,
            anchor=refs, box=np.array([[[3., 7.], [0., 9.]]]), displacement_cap=1.,
        )
        np.testing.assert_array_equal(ll, [[4., 5.]])
        self.assertEqual((info["lp_rows"], info["lp_vars"]), (5, 4))
        self.assertAlmostEqual(info["l1_objective"], 1. + 2.5 + 1.5 + 27.)

    def test_packing_residuals_and_boundary_distance(self):
        # The second macro is fixed. Packing is active on both axes, but
        # only x has a separation constraint. The y residual uses box bounds.
        target = np.array([[4., 5.], [10., 9.]])
        ll, info = solve_lp(
            target, np.full((2, 2), 2.), np.array([0., 0., 20., 20.]),
            [False, True], [100., 100.], lambda i, j, axis: 0.5 if j is None else 1.,
            rel={(0, 1): 0}, fit=False, pack=[(0, 1, 0, 2.), (0, 1, 1, 1.)],
            edge=[(0, 1, .5)], align=[(0, 1, 1, .25)], anchor=[(0, 0, 6., 2., 1.)],
            lines=[([0, 1], 0, .5)],
        )
        np.testing.assert_array_equal(ll, target)
        self.assertAlmostEqual(info["objective"], 20.)
        self.assertAlmostEqual(info["l1_objective"], 6. + 12.5 + 6.75 + 1. + 2. + 3.)


class PaperLegalizerTest(unittest.TestCase):
    def test_keeps_legal_canvas_layout_and_point_terminals(self):
        inst = instance([[0, 0], [20, 0], [100, 31]], [[20, 10], [30, 10], [0, 0]], fixed=(0, 2))
        inst["core"] = np.array([10, 10, 90, 90])
        ll, info = legalize(inst, variant="paper")
        np.testing.assert_array_equal(ll, inst["raw_ll"])
        self.assertTrue(info["metrics"]["legal"])

    def test_adds_edge_for_displacement_created_overlap(self):
        inst = instance([[20, 40], [24, 40], [58, 40]], [[20, 20]] * 3, fixed=(0,))
        ll, info = legalize(inst, variant="paper", prefer_legacy=False)
        np.testing.assert_allclose(ll, [[20, 40], [40, 40], [60, 40]])
        self.assertEqual(info["added_pairs"], 1)
        self.assertAlmostEqual(info["l1_norm"], 0.36)
        self.assertTrue(info["metrics"]["legal"])

    def test_reassigns_an_infeasible_overlap_axis(self):
        inst = instance([[0, 40], [30, 41], [60, 42]], [[40, 20]] * 3)
        ll, info = legalize(inst, variant="paper", prefer_legacy=False)
        self.assertGreater(info["axes_changed"], 0)
        self.assertTrue(info["metrics"]["legal"])
        self.assertTrue(ll[0, 0] + 40 <= ll[1, 0] + 1e-5 or ll[0, 1] + 20 <= ll[1, 1] + 1e-5)

    def test_backtracks_for_a_small_crowded_layout(self):
        rng = np.random.default_rng(423)
        for _ in range(3):
            centres = rng.uniform(0.55, 1.45, (5, 2))
            size = rng.uniform(0.55, 0.98, (5, 2))
        inst = instance(centres - size / 2, size, canvas=(2, 2))
        _, info = legalize(inst, variant="paper", prefer_legacy=False)
        self.assertTrue(info["metrics"]["legal"])
        self.assertGreater(info["axes_changed"], 0)

    def test_legacy_preference_selects_only_an_optimal_solution(self):
        inst = instance([[30, 40], [45, 40]], [[20, 10]] * 2, canvas=(100, 200))
        target = np.array([[25, 40], [45, 40]])
        ll, info = project_paper(inst, lambda: target)
        np.testing.assert_allclose(ll, target, atol=1e-5)
        self.assertAlmostEqual(info["primary_l1_norm"], 0.1, places=6)
        self.assertAlmostEqual(info["l1_norm"], 0.1, places=6)
        self.assertEqual(info["legacy_tiebreak"], "applied")

    def test_rejects_conflicting_fixed_macros(self):
        inst = instance([[20, 40], [24, 40]], [[20, 20]] * 2, fixed=(0, 1))
        with self.assertRaisesRegex(RuntimeError, "feasible separation axes"):
            legalize(inst, variant="paper", prefer_legacy=False)


class GuidedLegalizerTest(unittest.TestCase):
    def test_uses_bank_projection_and_preserves_fixed_macros_and_terminals(self):
        inst = instance(
            [[35, 35], [42, 36], [100, 45], [60, 85], [180, 60]],
            [[20, 10], [20, 10], [35, 18], [12, 12], [0, 0]],
            fixed=(3, 4), canvas=(160, 120),
        )
        inst.update(
            names=["top/bank/m0", "top/bank/m1", "top/logic", "top/fixed", "port"],
            core=np.array([5, 5, 155, 115]),
            edge_index=np.array([[0, 0], [1, 4]]),
            edge_attr=np.ones((2, 1)),
        )
        with patch.dict(VARIANTS_DPS, DPS=lambda *_: self.fail("guided projection called the legacy solver")):
            ll, info = legalize(inst)
            repeated, _ = legalize(inst, variant="guided")
        self.assertNotIn("guided_fallback", info)
        self.assertGreater(info["n_banks"], 0)
        self.assertTrue(info["metrics"]["legal"])
        self.assertIn("target_l1_um", info)
        np.testing.assert_array_equal(ll[inst["fixed"]], inst["raw_ll"][inst["fixed"]])
        np.testing.assert_array_equal(ll, repeated)

    def test_places_a_bank_of_large_macros_along_the_edge(self):
        inst = instance([[7, 16], [7, 22], [7, 27]], [[20, 12]] * 3)
        inst.update(names=["top/bank/m0", "top/bank/m1", "top/bank/m2"],
                    core=np.array([0, 0, 100, 100]), design="test")
        for mode in ("cand", "elong", "minl"):
            with self.subTest(mode=mode):
                _, info = legalize(inst, params={"dps_mode": mode, "dp_bank_area": 0.10}, variant="guided")
                self.assertNotIn("guided_fallback", info)
                self.assertGreater(info["n_bands"], 0)
                self.assertTrue(info["metrics"]["legal"])

    def test_falls_back_to_canvas_for_a_fixed_macro_outside_the_core(self):
        inst = instance([[2, 30], [15, 30]], [[20, 20], [20, 20]], fixed=(0,))
        inst["core"] = np.array([10, 10, 90, 90])
        ll, info = legalize(inst, variant="guided")
        self.assertIn("guided_fallback", info)
        self.assertTrue(info["metrics"]["legal"])
        np.testing.assert_array_equal(ll[0], inst["raw_ll"][0])


class ReferenceL1LegalizerTest(unittest.TestCase):
    def test_folds_anchors_into_a_single_lower_weighted_median(self):
        target = np.array([[2.0, 9.0], [3.0, 4.0]])
        anchors = [(0, 0, -2.0, 1.0, 1.0), (0, 1, 7.0, 3.0, 0.0), (1, 0, 0.0, 5.0, 0.0)]
        reference = _reference_targets(target, anchors, np.array([False, True]))
        np.testing.assert_array_equal(reference, [[-3.0, 7.0], [3.0, 4.0]])
        np.testing.assert_array_equal(target, [[2.0, 9.0], [3.0, 4.0]])

    def test_reports_reference_from_last_successful_macro_solve(self):
        inst = instance([[30, 35], [60, 35]], [[20, 10]] * 2, canvas=(100, 120))
        inst.update(names=["left", "right"], design="test")
        references = []

        def track_solve(target, size, dom, fixed, weights, gap_fn, **kw):
            if "ref_ll" in kw:
                self.assertFalse(any(key in kw for key in ("anchor", "lines", "pack", "edge")))
                np.testing.assert_array_equal(weights, np.ones(len(target)))
                if len(references) == 2:
                    raise RuntimeError("injected close failure")
                references.append(target.copy())
            return solve_lp(target, size, dom, fixed, weights, gap_fn, **kw)

        with patch("projections_dplus.solve_lp", side_effect=track_solve), patch(
            "projections_dplus._closable", side_effect=[([], [(0, 0)], {}), ([], [(0, 2)], {})]
        ):
            ll, info = legalize(
                inst,
                params={"dp_kappa": 0.0, "dp_snap_tol": 0.0, "pin_keepout": 0.0, "d_close_rounds": 2},
                variant="reference_l1",
            )
        self.assertTrue(info["metrics"]["legal"])
        self.assertNotIn("reference_l1_fallback", info)
        self.assertEqual(info["close_errors"], ["injected close failure"])
        self.assertNotEqual(references[0][0, 0], references[1][0, 0])
        delta = np.abs(ll - references[1])
        self.assertAlmostEqual(info["reference_l1_um"], delta.sum())
        self.assertAlmostEqual(info["reference_l1_norm"], (delta * (2 / inst["canvas"])).sum())

    def test_point_terminals_need_no_reference_projection(self):
        inst = instance([[101, 40]], [[0, 0]], fixed=(0,))
        ll, info = legalize(inst, variant="reference_l1")
        self.assertNotIn("reference_l1_fallback", info)
        self.assertEqual(info["reference_l1_um"], 0.0)
        self.assertEqual(info["reference_l1_norm"], 0.0)
        np.testing.assert_array_equal(ll, inst["raw_ll"])

    def test_fixed_macro_outside_core_uses_canvas_fallback(self):
        inst = instance([[2, 30], [15, 30]], [[20, 20]] * 2, fixed=(0,))
        inst["core"] = np.array([10, 10, 90, 90])
        ll, info = legalize(inst, variant="reference_l1")
        self.assertIn("reference_l1_fallback", info)
        self.assertNotIn("reference_l1_norm", info)
        self.assertTrue(info["metrics"]["legal"])
        np.testing.assert_array_equal(ll[0], inst["raw_ll"][0])


if __name__ == "__main__":
    unittest.main()
