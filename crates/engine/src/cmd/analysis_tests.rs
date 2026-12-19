//! Static stress through Nightfall's study runner. With `SOLIDCRAFT_NIGHTFALL` naming `nf` the
//! cantilever is checked against beam theory; without it, only the refusals that need no solver.

use cad_geom::det::DetMath;
use serde_json::{Value, json};

use crate::Session;

fn nightfall() -> bool {
    std::env::var_os(super::NF).is_some_and(|v| !v.is_empty())
}

/// An aluminium cantilever 200 mm long, 10 x 10 mm, along X from the origin.
fn cantilever() -> Session {
    let mut s = Session::default();
    s.execute("solid.box", &json!({"length": 200, "width": 10, "height": 10, "body_name": "Beam"})).unwrap();
    s.execute("material.assign", &json!({"bodies": ["Beam"], "material": "Aluminum"})).unwrap();
    s
}

fn tip_load() -> Value {
    json!({"fixed": [[0, 5, 5]], "loads": [{"faces": [[200, 5, 5]], "force": [0, 0, -10]}], "mesh_size": 3.3})
}

#[test]
fn study_preserves_face_points_and_load_units_without_a_solver() {
    let mut p = tip_load();
    p["loads"].as_array_mut().unwrap().push(json!({"faces": [[100, 5, 10], [100, 5, 0]], "pressure": 0.25}));
    let study = super::study_spec("analysis.static_stress", &p, 69_000.0, 0.33, 3.3).unwrap();
    assert_eq!(study["kind"], "static_structural");
    assert_eq!(study["material"], json!({"youngs_modulus": "69000 MPa", "poisson_ratio": 0.33}));
    assert_eq!(study["mesh"]["size"], "3.3 mm");
    assert_eq!(
        study["boundaries"],
        json!([
            {"type": "fixed", "faces": {"points": [[0.0, 5.0, 5.0]]}},
            {"type": "force", "faces": {"points": [[200.0, 5.0, 5.0]]}, "value": ["0 N", "0 N", "-10 N"]},
            {"type": "pressure", "faces": {"points": [[100.0, 5.0, 10.0], [100.0, 5.0, 0.0]]}, "value": "0.25 MPa"}
        ])
    );
}

#[test]
fn study_refuses_ambiguous_loads_and_invalid_faces_without_a_solver() {
    for (load, field) in [
        (json!({"faces": [[100, 5, 10]], "force": [1, 0, 0], "pressure": 0.25}), "loads[1]"),
        (json!({"faces": [[100, 5, 10]], "force": [1, 0]}), "loads[1].force"),
        (json!({"faces": [], "pressure": 0.25}), "loads[1].faces"),
    ] {
        let mut p = tip_load();
        p["loads"].as_array_mut().unwrap().push(load);
        let error = super::study_spec("analysis.static_stress", &p, 69_000.0, 0.33, 3.3).unwrap_err();
        assert!(error.to_string().contains(field), "{error}");
    }
}

#[test]
fn a_cantilever_bends_as_beam_theory_says() {
    if !nightfall() {
        eprintln!("SOLIDCRAFT_NIGHTFALL is not set: skipping");
        return;
    }
    let mut s = cantilever();
    let r = s.execute("analysis.static_stress", &tip_load()).unwrap();
    // P L³ / 3 E I for 10 N at the tip of the 200 mm aluminium (69 GPa) beam.
    let (p, l, e, i): (f64, f64, f64, f64) = (10.0, 200.0, 69_000.0, 10.0f64.det_powi(4) / 12.0);
    let beam = p * l.det_powi(3) / (3.0 * e * i);
    let d = r["max_displacement_mm"].as_f64().unwrap();
    assert!((d - beam).abs() < 0.02 * beam, "{d} vs {beam}");
    // The reactions balance the load.
    for c in 0..3 {
        let sum = r["applied_n"][c].as_f64().unwrap() + r["reaction_n"][c].as_f64().unwrap();
        assert!(sum.abs() < 1e-6, "component {c}: {sum}");
    }
    // Bending stress M c / I = 12 MPa at the root, raised at the clamped corners; aluminium yields
    // at 276 MPa: a safety factor well above one.
    let stress = r["max_von_mises_mpa"].as_f64().unwrap();
    assert!(stress > 12.0 && stress < 30.0, "{stress}");
    let sf = r["safety_factor"].as_f64().unwrap();
    assert!((sf - 276.0 / stress).abs() < 1e-9, "{sf}");
    assert_eq!(r["material"]["name"], "Aluminum");
    // The surface peaks at the clamped root, where the held face meets the free ones.
    let root = r["surface_peak"]["at"][0].as_f64().unwrap();
    assert!(root < 10.0, "{r}");
}

/// Leaving out the clamped root reads the beam's own bending stress: M c / I, 12 MPa at 20 mm
/// from the root falling to 0 at the tip, so the peak outside a 20 mm zone is near 10.8 MPa.
#[test]
#[ignore = "needs Nightfall's nf: set SOLIDCRAFT_NIGHTFALL and run with --ignored"]
fn the_peak_outside_the_held_end_is_the_beams_bending_stress() {
    assert!(nightfall(), "SOLIDCRAFT_NIGHTFALL must name Nightfall's nf for this test");
    let mut s = cantilever();
    let mut p = tip_load();
    p["exclude"] = json!([{"at": [0, 5, 5], "radius_mm": 20}]);
    let r = s.execute("analysis.static_stress", &p).unwrap();
    let outside = &r["peak_outside"];
    let v = outside["von_mises_mpa"].as_f64().unwrap();
    assert!((v - 10.8).abs() < 0.15 * 10.8, "{r}");
    assert!(outside["at"][0].as_f64().unwrap() >= 15.0, "{r}");
    assert!(v <= r["surface_peak"]["von_mises_mpa"].as_f64().unwrap());
    assert!(outside["excluded"].as_u64().unwrap() > 0 && outside["excluded"].as_u64() < outside["points"].as_u64(), "{r}");
}

/// The field's peak, and the peak outside the zones, without a solver.
#[test]
fn hotspots_find_the_peak_and_the_peak_outside_the_zones() {
    let field = json!({
        "points": [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 20.0, 0.0, 0.0, 30.0, 0.0, 0.0],
        "von_mises": [50.0, 8.0, 12.0, 3.0],
    });
    let all = super::hotspots(&field, &[]).unwrap();
    assert_eq!(all, json!({"surface_peak": {"von_mises_mpa": 50.0, "at": [0.0, 0.0, 0.0]}}));
    let r = super::hotspots(&field, &[([0.0, 0.0, 0.0], 5.0)]).unwrap();
    assert_eq!(r["peak_outside"], json!({"von_mises_mpa": 12.0, "at": [20.0, 0.0, 0.0], "excluded": 1, "points": 4}));
    let none = super::hotspots(&field, &[([15.0, 0.0, 0.0], 100.0)]).unwrap();
    assert_eq!(none["peak_outside"], json!({"von_mises_mpa": null, "at": null, "excluded": 4, "points": 4}));
    // A field that doesn't add up is no answer.
    assert!(super::hotspots(&json!({"points": [0.0, 0.0], "von_mises": [1.0]}), &[]).is_none());
}

#[test]
fn exclusion_zones_are_checked_without_a_solver() {
    let cmd = "analysis.static_stress";
    assert!(super::zones(cmd, &json!({})).unwrap().is_empty());
    assert_eq!(super::zones(cmd, &json!({"exclude": [{"at": [1, 2, 3], "radius_mm": 4}]})).unwrap(), vec![([1.0, 2.0, 3.0], 4.0)]);
    for bad in [
        json!({"exclude": {}}),
        json!({"exclude": [{"at": [1, 2, 3]}]}),
        json!({"exclude": [{"at": [1, 2], "radius_mm": 1}]}),
        json!({"exclude": [{"at": [1, 2, 3], "radius_mm": -1}]}),
    ] {
        let e = super::zones(cmd, &bad).unwrap_err().to_string();
        assert!(e.contains("exclude"), "{bad}: {e}");
    }
}

#[test]
fn a_point_off_every_face_is_named_by_its_place() {
    if !nightfall() {
        return;
    }
    let mut s = cantilever();
    let mut p = tip_load();
    p["loads"][0]["faces"] = json!([[200, 50, 5]]);
    let e = s.execute("analysis.static_stress", &p).unwrap_err().to_string();
    assert!(e.contains("loads[0].faces[0]") && e.contains("no face"), "{e}");
}

#[test]
fn refusals_need_no_solver() {
    let mut s = cantilever();
    let mut cases = vec![
        (json!({"fixed": [[0, 5, 5]], "loads": [{"faces": [[200, 5, 5]]}]}), "force"),
        (json!({"fixed": [], "loads": [{"faces": [[200, 5, 5]], "force": [0, 0, -1]}]}), "fixed"),
        (json!({"fixed": [[0, 5, 5]], "loads": [{"faces": [[200, 5, 5]], "force": [0, 0, -1]}], "material": "Oak"}), "elastic"),
        (json!({"fixed": [[0, 5, 5]], "loads": [{"faces": [[200, 5, 5]], "force": [0, 0, -1]}], "mesh_size": -1}), "mesh_size"),
    ];
    if !nightfall() {
        // Without the solver every call says how to get it.
        cases = vec![(tip_load(), "SOLIDCRAFT_NIGHTFALL")];
    }
    for (p, words) in cases {
        let e = s.execute("analysis.static_stress", &p).unwrap_err().to_string();
        assert!(e.contains(words), "{p}: {e}");
    }
}

#[test]
fn a_mesh_coarser_than_the_walls_is_warned_about() {
    if !nightfall() {
        return;
    }
    // A square tube 20 x 20 x 2 mm, 100 mm long: walls 2 mm thick, meshed at 10 mm on request.
    let mut s = Session::default();
    s.execute("solid.box", &json!({"length": 100, "width": 20, "height": 20, "corner": [0, -10, -10], "body_name": "Tube"})).unwrap();
    s.execute("solid.box", &json!({"length": 100, "width": 16, "height": 16, "corner": [0, -8, -8], "operation": "cut"})).unwrap();
    s.execute("material.assign", &json!({"bodies": ["Tube"], "material": "Steel"})).unwrap();
    let p = json!({"fixed": [[0, 0, 9]], "loads": [{"faces": [[100, 0, 9]], "force": [0, 0, -100]}], "mesh_size": 10});
    let r = s.execute("analysis.static_stress", &p).unwrap();
    let warning = r["warning"].as_str().unwrap_or("");
    assert!(warning.contains("coarse") && warning.contains("mm thick"), "{r}");
}
