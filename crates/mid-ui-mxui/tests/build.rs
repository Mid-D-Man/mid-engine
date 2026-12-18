// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-mxui.md, section "load.rs"
// ============================================================================
//! Schema reader tests, driven by hand-built `MxValue` trees (no DixScript).

use mid_ui::{layout, Anchor, Color32, Flow, Insets, NodeId, Size, Sizing, Style};
use mid_ui_mxui::{build, build_with, BindKey, EnumTables, MxErrorKind, MxValue};

fn int(v: i64) -> MxValue {
    MxValue::Int(v)
}

fn text(v: &str) -> MxValue {
    MxValue::Str(v.to_string())
}

fn en(t: &str, f: &str) -> MxValue {
    MxValue::enum_value(t, f)
}

fn node(fields: Vec<(&str, MxValue)>) -> MxValue {
    MxValue::object(fields)
}

fn kids(children: Vec<MxValue>) -> MxValue {
    MxValue::Array(children)
}

fn fill(w: f64) -> MxValue {
    node(vec![("fill", MxValue::Float(w))])
}

fn err_of(v: &MxValue) -> (String, MxErrorKind) {
    match build::<f32>(v) {
        Ok(_) => panic!("expected an error"),
        Err(e) => (e.path, e.kind),
    }
}

fn rect(l: &mid_ui_mxui::Loaded<f32>, id: NodeId) -> (f32, f32, f32, f32) {
    let r = l.tree.rect(id).unwrap();
    (r.x, r.y, r.w, r.h)
}

// ── structure ───────────────────────────────────────────────────────────────

#[test]
fn an_empty_object_is_a_default_root() {
    let l = build::<f32>(&node(vec![])).unwrap();
    assert_eq!(l.tree.len(), 1);
    assert_eq!(*l.tree.style(l.tree.root()).unwrap(), Style::<f32>::default());
    assert!(l.names.is_empty() && l.meta.is_empty());
}

#[test]
fn children_keep_file_order_at_every_level() {
    let v = node(vec![
        ("id", text("r")),
        (
            "children",
            kids(vec![
                node(vec![("id", text("a"))]),
                node(vec![
                    ("id", text("b")),
                    ("children", kids(vec![node(vec![("id", text("b1"))]), node(vec![("id", text("b2"))])])),
                ]),
                node(vec![("id", text("c"))]),
            ]),
        ),
    ]);
    let l = build::<f32>(&v).unwrap();
    let t = &l.tree;
    let order = |id: NodeId| -> Vec<&str> {
        t.children(id).iter().map(|c| l.meta[c].name.as_deref().unwrap()).collect()
    };
    assert_eq!(order(t.root()), ["a", "b", "c"]);
    assert_eq!(order(l.names["b"]), ["b1", "b2"]);
    assert_eq!(t.len(), 6);
    assert_eq!(t.parent(l.names["b2"]), Some(l.names["b"]));
}

#[test]
fn every_style_field_is_read() {
    let v = node(vec![
        ("anchor", en("UiAnchor", "BottomRight")),
        ("flow", en("UiFlow", "Column")),
        ("width", int(120)),
        ("height", fill(2.0)),
        ("margin", int(4)),
        ("padding", kids(vec![int(1), int(2)])),
        ("gap", MxValue::Float(2.5)),
        ("visible", MxValue::Bool(false)),
        ("interactive", MxValue::Bool(true)),
        ("clip", MxValue::Bool(true)),
        ("background", MxValue::Color("#102030".into())),
        ("radius", int(6)),
    ]);
    let l = build::<f32>(&v).unwrap();
    let s = l.tree.style(l.tree.root()).unwrap();
    assert_eq!(s.anchor, Anchor::BottomRight);
    assert_eq!(s.flow, Flow::Column);
    assert_eq!(s.width, Sizing::Fixed(120.0));
    assert_eq!(s.height, Sizing::Fill(2.0));
    assert_eq!(s.margin, Insets::all(4.0));
    assert_eq!(s.padding, Insets::symmetric(1.0, 2.0));
    assert_eq!(s.gap, 2.5);
    assert!(!s.visible && s.interactive && s.clip);
    assert_eq!(s.background, Color32::from_hex("#102030").unwrap());
    assert_eq!(s.radius, 6.0);
}

#[test]
fn a_loaded_tree_lays_out_like_one_built_by_hand() {
    let v = node(vec![
        ("flow", en("UiFlow", "Row")),
        ("height", int(96)),
        (
            "children",
            kids(vec![
                node(vec![("id", text("hp")), ("width", int(120)), ("height", int(24))]),
                node(vec![("id", text("pause")), ("width", int(80)), ("height", int(24))]),
                node(vec![("id", text("rest")), ("width", fill(1.0)), ("height", int(24))]),
            ]),
        ),
    ]);
    let mut l = build::<f32>(&v).unwrap();
    layout::compute(&mut l.tree, Size::new(320.0, 200.0));
    assert_eq!(rect(&l, l.tree.root()), (0.0, 0.0, 320.0, 96.0));
    assert_eq!(rect(&l, l.names["hp"]), (0.0, 0.0, 120.0, 24.0));
    assert_eq!(rect(&l, l.names["pause"]), (120.0, 0.0, 80.0, 24.0));
    assert_eq!(rect(&l, l.names["rest"]), (200.0, 0.0, 120.0, 24.0));
}

#[test]
fn f32_and_f64_builds_agree() {
    let v = node(vec![
        ("flow", en("UiFlow", "Column")),
        ("padding", int(8)),
        ("gap", int(4)),
        (
            "children",
            kids(vec![
                node(vec![("height", int(24))]),
                node(vec![("height", fill(1.0)), ("margin", kids(vec![int(2), int(2)]))]),
            ]),
        ),
    ]);
    let mut a = build::<f32>(&v).unwrap();
    let mut b = build::<f64>(&v).unwrap();
    layout::compute(&mut a.tree, Size::new(320.0, 200.0));
    layout::compute(&mut b.tree, Size::new(320.0, 200.0));
    for (ia, ib) in a.tree.children(a.tree.root()).iter().zip(b.tree.children(b.tree.root())) {
        let (ra, rb) = (a.tree.rect(*ia).unwrap(), b.tree.rect(*ib).unwrap());
        assert_eq!((ra.x as f64, ra.y as f64, ra.w as f64, ra.h as f64), (rb.x, rb.y, rb.w, rb.h));
    }
}

#[test]
fn very_deep_files_build_on_a_tiny_stack() {
    const DEPTH: usize = 50_000;
    // Building and dropping a nested value is itself recursive, so do that on
    // a big stack; the reader under test runs on a deliberately small one.
    std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(|| {
            let mut v = node(vec![]);
            for _ in 0..DEPTH {
                v = node(vec![("children", kids(vec![v]))]);
            }
            let len = std::thread::scope(|s| {
                std::thread::Builder::new()
                    .stack_size(128 << 10)
                    .spawn_scoped(s, || build::<f32>(&v).map(|l| l.tree.len()))
                    .unwrap()
                    .join()
                    .unwrap()
            });
            assert_eq!(len.unwrap(), DEPTH + 1);
        })
        .unwrap()
        .join()
        .unwrap();
}

// ── names, metadata, bindings ───────────────────────────────────────────────

#[test]
fn metadata_is_kept_only_for_nodes_that_declare_some() {
    let v = node(vec![(
        "children",
        kids(vec![
            node(vec![
                ("id", text("hp")),
                ("kind", en("UiKind", "Label")),
                ("text", text("HP")),
                ("bind", text("player_health")),
            ]),
            node(vec![("width", int(10))]),
        ]),
    )]);
    let l = build::<f32>(&v).unwrap();
    let hp = l.names["hp"];
    let m = &l.meta[&hp];
    assert_eq!(m.kind.as_ref().map(|k| (k.type_name.as_str(), k.field.as_str())), Some(("UiKind", "Label")));
    assert_eq!(m.text.as_deref(), Some("HP"));
    let bind = m.bind.as_ref().unwrap();
    assert_eq!(bind.name, "player_health");
    assert_eq!(bind.key, BindKey::of("player_health"));
    let plain = l.tree.children(l.tree.root())[1];
    assert!(!l.meta.contains_key(&plain));
    assert_eq!(l.meta.len(), 1);
}

#[test]
fn spans_names_a_span_list_and_is_kept_as_metadata() {
    let v = node(vec![(
        "children",
        kids(vec![node(vec![("id", text("hint")), ("spans", text("hint_spans"))]), node(vec![("spans", text("only_spans"))]), node(vec![("text", text("plain"))])]),
    )]);
    let l = build::<f32>(&v).unwrap();
    let kids_of_root = l.tree.children(l.tree.root()).to_vec();
    let hint = &l.meta[&l.names["hint"]];
    assert_eq!((hint.spans.as_deref(), hint.text.as_deref()), (Some("hint_spans"), None));
    // A node that declares nothing but `spans` still has metadata, and a node with only `text` has no `spans`.
    let only = &l.meta[&kids_of_root[1]];
    assert_eq!((only.spans.as_deref(), only.name.as_deref()), (Some("only_spans"), None));
    let plain = &l.meta[&kids_of_root[2]];
    assert_eq!((plain.spans.as_deref(), plain.text.as_deref()), (None, Some("plain")));
    assert_eq!(l.meta.len(), 3);
}

#[test]
fn a_node_with_text_and_spans_is_rejected_at_the_spans_path() {
    let v = node(vec![("children", kids(vec![node(vec![("text", text("a")), ("spans", text("b"))])]))]);
    let (path, kind) = err_of(&v);
    assert_eq!(path, "root.children[0].spans");
    assert_eq!(kind, MxErrorKind::TextAndSpans);
    // Whichever comes first in the file.
    let (path, kind) = err_of(&node(vec![("spans", text("b")), ("text", text("a"))]));
    assert_eq!((path.as_str(), kind), ("root.spans", MxErrorKind::TextAndSpans));
}

#[test]
fn bind_keys_are_fnv1a_32_and_const() {
    const HEALTH: BindKey = BindKey::of("player_health");
    assert_eq!(BindKey::of("").0, 0x811c_9dc5);
    assert_eq!(BindKey::of("a").0, 0xe40c_292c);
    assert_eq!(BindKey::of("foobar").0, 0xbf9c_f968);
    assert_eq!(HEALTH, BindKey::of("player_health"));
    assert_ne!(BindKey::of("player_health"), BindKey::of("player_mana"));
}

#[test]
fn two_nodes_may_share_one_binding_name() {
    let v = node(vec![(
        "children",
        kids(vec![node(vec![("bind", text("score"))]), node(vec![("bind", text("score"))])]),
    )]);
    assert!(build::<f32>(&v).is_ok());
}

#[test]
fn different_names_with_one_hash_are_rejected() {
    // "glbvs" and "yacxa" are both 0xa1bc9a4f under FNV-1a 32.
    assert_eq!(BindKey::of("glbvs"), BindKey::of("yacxa"));
    let v = node(vec![(
        "children",
        kids(vec![node(vec![("bind", text("glbvs"))]), node(vec![("bind", text("yacxa"))])]),
    )]);
    let (path, kind) = err_of(&v);
    assert_eq!(path, "root.children[1].bind");
    assert_eq!(kind, MxErrorKind::BindCollision { first: "glbvs".into(), second: "yacxa".into() });
}

#[test]
fn duplicate_ids_are_rejected_with_the_second_nodes_path() {
    let v = node(vec![
        ("id", text("x")),
        ("children", kids(vec![node(vec![]), node(vec![("id", text("x"))])])),
    ]);
    let (path, kind) = err_of(&v);
    assert_eq!(path, "root.children[1].id");
    assert_eq!(kind, MxErrorKind::DuplicateName("x".into()));
}

// ── field values ────────────────────────────────────────────────────────────

#[test]
fn sizing_accepts_a_number_fit_or_a_fill_object_only() {
    let one = |w: MxValue| build::<f32>(&node(vec![("width", w)])).map(|l| l.tree.style(l.tree.root()).unwrap().width);
    assert_eq!(one(int(50)).unwrap(), Sizing::Fixed(50.0));
    assert_eq!(one(MxValue::Float(0.5)).unwrap(), Sizing::Fixed(0.5));
    assert_eq!(one(fill(3.0)).unwrap(), Sizing::Fill(3.0));
    assert_eq!(one(text("fit")).unwrap(), Sizing::Fit);
    assert_eq!(one(node(vec![("px", int(1))])).unwrap_err().kind, MxErrorKind::BadSizing);
    assert_eq!(one(node(vec![])).unwrap_err().kind, MxErrorKind::BadSizing);
    // A string that is not `fit` is a size that does not exist, not a wrong type.
    for bad in ["wide", "Fit", "fit ", ""] {
        assert_eq!(one(text(bad)).unwrap_err().kind, MxErrorKind::BadSizing, "{bad:?}");
    }
    assert_eq!(
        one(MxValue::Bool(true)).unwrap_err().kind,
        MxErrorKind::WrongType { expected: "number, \"fit\" or fill object", found: "bool" }
    );
}

#[test]
fn fit_works_on_height_too_and_the_error_says_all_three_forms() {
    let l = build::<f32>(&node(vec![("width", text("fit")), ("height", text("fit"))])).unwrap();
    let style = l.tree.style(l.tree.root()).unwrap();
    assert_eq!((style.width, style.height), (Sizing::Fit, Sizing::Fit));
    let e = build::<f32>(&node(vec![("height", text("tall"))])).err().unwrap();
    assert_eq!(e.to_string(), "root.height: a size is a number, `\"fit\"` or `{ fill = weight }`");
}

#[test]
fn insets_take_one_two_or_four_numbers() {
    let one = |m: MxValue| build::<f32>(&node(vec![("margin", m)])).map(|l| l.tree.style(l.tree.root()).unwrap().margin);
    assert_eq!(one(int(3)).unwrap(), Insets::all(3.0));
    assert_eq!(one(kids(vec![int(1), int(2)])).unwrap(), Insets::symmetric(1.0, 2.0));
    assert_eq!(one(kids(vec![int(1), int(2), int(3), int(4)])).unwrap(), Insets::new(1.0, 2.0, 3.0, 4.0));
    assert_eq!(one(kids(vec![int(1), int(2), int(3)])).unwrap_err().kind, MxErrorKind::BadInsets(3));
    assert_eq!(one(kids(vec![])).unwrap_err().kind, MxErrorKind::BadInsets(0));
    assert_eq!(
        one(kids(vec![int(1), text("x")])).unwrap_err().kind,
        MxErrorKind::WrongType { expected: "number", found: "string" }
    );
}

#[test]
fn colors_accept_three_four_six_and_eight_digit_forms() {
    let one = |c: &str| {
        build::<f32>(&node(vec![("background", MxValue::Color(c.into()))]))
            .map(|l| l.tree.style(l.tree.root()).unwrap().background)
    };
    assert_eq!(one("#F80").unwrap(), Color32::from_hex("#FF8800").unwrap());
    assert_eq!(one("#F808").unwrap(), Color32::from_hex("#FF880088").unwrap());
    assert_eq!(one("#1E1E2E").unwrap(), Color32::from_hex("#1E1E2E").unwrap());
    assert_eq!(one("#1E1E2E80").unwrap(), Color32::from_hex("#1E1E2E80").unwrap());
    for bad in ["#12", "#12345", "#GGGGGG", "#+F0000", "FF0000", "", "#"] {
        assert_eq!(one(bad).unwrap_err().kind, MxErrorKind::BadColor(bad.into()), "{bad}");
    }
}

#[test]
fn enums_must_be_the_right_type_and_a_known_variant() {
    let anchor = |v: MxValue| err_of(&node(vec![("anchor", v)])).1;
    assert_eq!(
        anchor(en("UiFlow", "Row")),
        MxErrorKind::WrongEnum { expected: "UiAnchor", found: "UiFlow".into() }
    );
    assert_eq!(
        anchor(en("UiAnchor", "Middle")),
        MxErrorKind::UnknownVariant { enum_name: "UiAnchor", found: "Middle".into() }
    );
    assert_eq!(anchor(text("Center")), MxErrorKind::WrongType { expected: "enum", found: "string" });
    let flow = err_of(&node(vec![("flow", en("UiFlow", "Grid"))])).1;
    assert_eq!(flow, MxErrorKind::UnknownVariant { enum_name: "UiFlow", found: "Grid".into() });
}

#[test]
fn kind_accepts_any_enum() {
    let l = build::<f32>(&node(vec![("kind", en("MyWidgets", "Gauge"))])).unwrap();
    assert_eq!(l.meta[&l.tree.root()].kind.as_ref().unwrap().type_name, "MyWidgets");
}

#[test]
fn align_takes_any_of_the_nine_anchors_and_is_kept_as_metadata() {
    use mid_ui::Anchor;
    for (variant, expect) in [
        ("TopLeft", Anchor::TopLeft),
        ("Top", Anchor::Top),
        ("TopRight", Anchor::TopRight),
        ("Left", Anchor::Left),
        ("Center", Anchor::Center),
        ("Right", Anchor::Right),
        ("BottomLeft", Anchor::BottomLeft),
        ("Bottom", Anchor::Bottom),
        ("BottomRight", Anchor::BottomRight),
    ] {
        let l = build::<f32>(&node(vec![("align", en("UiAnchor", variant))])).unwrap();
        let meta = &l.meta[&l.tree.root()];
        assert_eq!(meta.align, Some(expect), "{variant}");
        // It is metadata for the text and does not move the node's children: the node's own `anchor` is a different field.
        assert_eq!(l.tree.style(l.tree.root()).unwrap().anchor, Anchor::TopLeft, "{variant}");
    }
    // A node that declares only `align` still has metadata, and one that declares nothing has none.
    let v = node(vec![("children", kids(vec![node(vec![("align", en("UiAnchor", "Right"))]), node(vec![])]))]);
    let l = build::<f32>(&v).unwrap();
    assert_eq!(l.meta.len(), 1);
}

#[test]
fn align_and_anchor_are_separate_fields() {
    use mid_ui::Anchor;
    let l = build::<f32>(&node(vec![("anchor", en("UiAnchor", "BottomRight")), ("align", en("UiAnchor", "Left"))])).unwrap();
    assert_eq!(l.tree.style(l.tree.root()).unwrap().anchor, Anchor::BottomRight);
    assert_eq!(l.meta[&l.tree.root()].align, Some(Anchor::Left));
}

#[test]
fn align_must_be_an_anchor_at_its_own_path() {
    let align = |v: MxValue| err_of(&node(vec![("children", kids(vec![node(vec![("align", v)])]))]));
    let (path, kind) = align(en("UiFlow", "Row"));
    assert_eq!(path, "root.children[0].align");
    assert_eq!(kind, MxErrorKind::WrongEnum { expected: "UiAnchor", found: "UiFlow".into() });
    assert_eq!(align(en("UiAnchor", "Middle")).1, MxErrorKind::UnknownVariant { enum_name: "UiAnchor", found: "Middle".into() });
    assert_eq!(align(text("center")).1, MxErrorKind::WrongType { expected: "enum", found: "string" });
}

// ── errors carry paths ──────────────────────────────────────────────────────

#[test]
fn an_unknown_field_is_an_error_at_its_own_path() {
    let v = node(vec![("children", kids(vec![node(vec![]), node(vec![("widht", int(5))])]))]);
    let (path, kind) = err_of(&v);
    assert_eq!(path, "root.children[1].widht");
    assert_eq!(kind, MxErrorKind::UnknownField("widht".into()));
}

#[test]
fn wrong_types_name_the_field_and_what_was_found() {
    let cases: Vec<(&str, MxValue, &str, &str)> = vec![
        ("visible", int(1), "bool", "int"),
        ("clip", text("yes"), "bool", "string"),
        ("gap", text("2"), "number", "string"),
        ("id", int(7), "string", "int"),
        ("spans", int(7), "string", "int"),
        ("background", text("#FFF"), "color", "string"),
        ("children", int(0), "array", "int"),
    ];
    for (field, value, expected, found) in cases {
        let (path, kind) = err_of(&node(vec![(field, value)]));
        assert_eq!(path, format!("root.{field}"));
        assert_eq!(kind, MxErrorKind::WrongType { expected, found }, "{field}");
    }
}

#[test]
fn nodes_must_be_objects() {
    let (path, kind) = err_of(&int(3));
    assert_eq!(path, "root");
    assert_eq!(kind, MxErrorKind::WrongType { expected: "object", found: "int" });
    let (path, _) = err_of(&node(vec![("children", kids(vec![node(vec![]), text("x")]))]));
    assert_eq!(path, "root.children[1]");
}

#[test]
fn errors_deep_in_the_tree_report_the_full_path() {
    // Indices differ per level (2, then 1) so a reversed path cannot pass.
    let bad = node(vec![("margin", kids(vec![int(1), int(2), int(3)]))]);
    let v = node(vec![(
        "children",
        kids(vec![
            node(vec![]),
            node(vec![]),
            node(vec![("children", kids(vec![node(vec![]), bad]))]),
        ]),
    )]);
    let (path, kind) = err_of(&v);
    assert_eq!(path, "root.children[2].children[1].margin");
    assert_eq!(kind, MxErrorKind::BadInsets(3));
}

#[test]
fn errors_display_their_path_and_message() {
    let e = build::<f32>(&node(vec![("widht", int(1))])).err().unwrap();
    assert_eq!(e.to_string(), "root.widht: unknown field `widht`");
    let e = build::<f32>(&node(vec![("text", text("a")), ("spans", text("b"))])).err().unwrap();
    assert_eq!(e.to_string(), "root.spans: a node has `text` or `spans`, not both");
}

// ── integer enum values (what a QuickFunc argument becomes) ─────────────────

fn tables() -> EnumTables {
    let mut t = EnumTables::new();
    t.insert("UiAnchor", [("TopLeft", 0), ("Center", 4), ("BottomRight", 8)]);
    t.insert("UiFlow", [("Stack", 0), ("Row", 1), ("Column", 2)]);
    t.insert("UiKind", [("Label", 0), ("Button", 1)]);
    t
}

fn with_tables(v: &MxValue) -> Result<mid_ui_mxui::Loaded<f32>, mid_ui_mxui::MxError> {
    build_with::<f32>(v, &tables())
}

#[test]
fn integers_decode_through_the_declared_enums() {
    let v = node(vec![
        ("anchor", int(4)),
        ("flow", int(2)),
        ("kind", int(1)),
    ]);
    let l = with_tables(&v).unwrap();
    let s = l.tree.style(l.tree.root()).unwrap();
    assert_eq!(s.anchor, Anchor::Center);
    assert_eq!(s.flow, Flow::Column);
    let kind = l.meta[&l.tree.root()].kind.as_ref().unwrap();
    assert_eq!((kind.type_name.as_str(), kind.field.as_str()), ("UiKind", "Button"));
}

#[test]
fn explicit_values_decode_not_declaration_order() {
    // Center is 4 here, not 1: the integer is a value, not an index.
    let l = with_tables(&node(vec![("anchor", int(4))])).unwrap();
    assert_eq!(l.tree.style(l.tree.root()).unwrap().anchor, Anchor::Center);
    let e = with_tables(&node(vec![("anchor", int(1))])).err().unwrap();
    assert_eq!(e.kind, MxErrorKind::UnknownVariant { enum_name: "UiAnchor", found: "1".into() });
}

#[test]
fn an_integer_with_no_declared_enum_cannot_be_decoded() {
    let e = build::<f32>(&node(vec![("anchor", int(0))])).err().unwrap();
    assert_eq!((e.path.as_str(), e.kind), ("root.anchor", MxErrorKind::EnumNotDeclared("UiAnchor")));
    let mut partial = EnumTables::new();
    partial.insert("UiAnchor", [("TopLeft", 0)]);
    let e = build_with::<f32>(&node(vec![("flow", int(0))]), &partial).err().unwrap();
    assert_eq!(e.kind, MxErrorKind::EnumNotDeclared("UiFlow"));
    let e = build_with::<f32>(&node(vec![("kind", int(0))]), &partial).err().unwrap();
    assert_eq!(e.kind, MxErrorKind::EnumNotDeclared("UiKind"));
}

#[test]
fn an_unknown_integer_names_the_value_and_the_path() {
    let v = node(vec![("children", kids(vec![node(vec![("flow", int(7))])]))]);
    let e = with_tables(&v).err().unwrap();
    assert_eq!(e.path, "root.children[0].flow");
    assert_eq!(e.kind, MxErrorKind::UnknownVariant { enum_name: "UiFlow", found: "7".into() });
    let e = with_tables(&node(vec![("anchor", int(-1))])).err().unwrap();
    assert_eq!(e.kind, MxErrorKind::UnknownVariant { enum_name: "UiAnchor", found: "-1".into() });
}

#[test]
fn real_enum_values_and_integers_can_be_mixed_in_one_file() {
    let v = node(vec![
        ("anchor", en("UiAnchor", "BottomRight")),
        ("flow", int(1)),
    ]);
    let l = with_tables(&v).unwrap();
    let s = l.tree.style(l.tree.root()).unwrap();
    assert_eq!((s.anchor, s.flow), (Anchor::BottomRight, Flow::Row));
}

#[test]
fn a_real_enum_of_the_wrong_type_is_still_rejected_when_tables_exist() {
    let e = with_tables(&node(vec![("anchor", en("UiFlow", "Row"))])).err().unwrap();
    assert_eq!(e.kind, MxErrorKind::WrongEnum { expected: "UiAnchor", found: "UiFlow".into() });
}

#[test]
fn variants_sharing_a_value_decode_the_same_way_every_time() {
    let mut t = EnumTables::new();
    t.insert("UiAnchor", [("Top", 1), ("Left", 1)]);
    for _ in 0..3 {
        let l = build_with::<f32>(&node(vec![("anchor", int(1))]), &t).unwrap();
        assert_eq!(l.tree.style(l.tree.root()).unwrap().anchor, Anchor::Left);
    }
    assert_eq!(t.variant_name("UiAnchor", 1), Some("Left"));
    assert_eq!(t.variant_value("UiAnchor", "Top"), Some(1));
    assert!(t.declares("UiAnchor") && !t.declares("Nope"));
}

#[test]
fn the_error_for_an_undeclared_enum_reads_clearly() {
    let e = build::<f32>(&node(vec![("anchor", int(0))])).err().unwrap();
    assert_eq!(e.to_string(), "root.anchor: the file declares no enum `UiAnchor`, so an integer here cannot be decoded");
}
