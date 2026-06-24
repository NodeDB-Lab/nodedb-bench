//! Synthetic LDBC-SNB-projected social graph generator for LSQB-style
//! (Labelled Subgraph Query Benchmark) labelled subgraph matching.
//!
//! This builds a small, deterministic social graph projected from the LDBC
//! Social Network Benchmark schema: persons knowing persons, forums containing
//! posts, comments replying to posts, tags grouped into tag classes, and so on.
//! The graph carries 8 node labels and 11 edge types — enough structure to
//! exercise labelled multi-hop, variable-length, triangle, and self-join
//! patterns the way LSQB does.
//!
//! The graph is fully deterministic for a given [`SnbConfig::seed`]: every
//! random endpoint choice flows from a seeded [`Lcg64`] (no `rand`, no time,
//! no thread randomness). It is loaded ONCE per bench run (via `thread_local!`
//! init in the bench binary) and kept alive for all iterations — the per-edge
//! pgwire load cost is paid once, exactly like the Graphalytics R-MAT loader.
//!
//! Counts are kept proportional and small (total edges in the tens of
//! thousands for the `small()` config) so the one-time load over per-edge
//! pgwire `GRAPH INSERT EDGE` is acceptable.

use crate::graph::{GraphFixture, Lcg64};

/// Configuration for the synthetic SNB-projected graph.
pub struct SnbConfig {
    /// Number of `Person` nodes. All other entity counts are derived from this.
    pub persons: usize,
    /// Deterministic RNG seed. Same seed → identical graph.
    pub seed: u64,
}

impl SnbConfig {
    /// Small default: 400 persons → tens of thousands of edges. Cheap enough to
    /// load once over per-edge pgwire while still exercising every pattern.
    pub fn small() -> Self {
        Self {
            persons: 400,
            seed: 0x5142_4253_4e42_0001,
        }
    }
}

/// Handle to a loaded SNB-projected graph, carrying a known anchor node id that
/// queries can use as a stable starting point / parameter.
pub struct SnbGraph {
    /// A `Person` node id guaranteed to exist (always `p0`).
    pub anchor_person: String,
}

/// Deterministically generate and load the SNB-projected graph into `g`.
///
/// All randomness flows from a [`Lcg64`] seeded with `cfg.seed`; only
/// [`GraphFixture::insert_edge`] and [`GraphFixture::label`] are used to mutate
/// the graph. Progress is reported via `eprintln!` like the Graphalytics loader.
///
/// Node-id prefixes / labels (must match the LSQB queries verbatim):
///   `p{i}`   → `Person`         `f{i}`   → `Forum`
///   `po{i}`  → `Post`           `c{i}`   → `Comment`
///   `t{i}`   → `Tag`            `tc{i}`  → `TagClass`
///   `pl{i}`  → `Place`          `org{i}` → `Organisation`
///
/// Edge types (11): `KNOWS`, `HAS_MEMBER`, `HAS_MODERATOR`, `CONTAINER_OF`,
/// `HAS_CREATOR`, `REPLY_OF`, `HAS_TAG`, `HAS_TYPE`, `IS_SUBCLASS_OF`,
/// `IS_LOCATED_IN`, `WORK_AT`.
pub fn load_snb(g: &GraphFixture, cfg: &SnbConfig) -> SnbGraph {
    let persons = cfg.persons.max(1);
    let forums = (persons / 4).max(1);
    let posts = (persons / 2).max(1);
    let comments = persons.max(1);
    let tags = (persons / 8).max(1);
    let tagclasses = 8usize;
    let places = 16usize;
    let orgs = 8usize;

    eprintln!(
        "lsqb: loading SNB-projected graph (persons={persons}, forums={forums}, \
         posts={posts}, comments={comments}, tags={tags}, tagclasses={tagclasses}, \
         places={places}, orgs={orgs}, seed={:#x}) into '{}'",
        cfg.seed, g.collection
    );

    let mut rng = Lcg64::new(cfg.seed);
    let mut edges: usize = 0;

    // ── Nodes + labels ──────────────────────────────────────────────────────
    for i in 0..persons {
        g.label(&format!("p{i}"), "Person");
    }
    for i in 0..forums {
        g.label(&format!("f{i}"), "Forum");
    }
    for i in 0..posts {
        g.label(&format!("po{i}"), "Post");
    }
    for i in 0..comments {
        g.label(&format!("c{i}"), "Comment");
    }
    for i in 0..tags {
        g.label(&format!("t{i}"), "Tag");
    }
    for i in 0..tagclasses {
        g.label(&format!("tc{i}"), "TagClass");
    }
    for i in 0..places {
        g.label(&format!("pl{i}"), "Place");
    }
    for i in 0..orgs {
        g.label(&format!("org{i}"), "Organisation");
    }

    // ── KNOWS: Person → Person, avg out-degree ~8, no self-loops ─────────────
    let knows_degree = 8usize;
    for i in 0..persons {
        for _ in 0..knows_degree {
            let j = rng.next_below(persons as u64) as usize;
            if j == i {
                continue;
            }
            g.insert_edge(&format!("p{i}"), &format!("p{j}"), "KNOWS");
            edges += 1;
        }
    }

    // ── HAS_MEMBER / HAS_MODERATOR: Forum → Person ───────────────────────────
    for i in 0..forums {
        // ~5 members per forum.
        for _ in 0..5 {
            let p = rng.next_below(persons as u64) as usize;
            g.insert_edge(&format!("f{i}"), &format!("p{p}"), "HAS_MEMBER");
            edges += 1;
        }
        let m = rng.next_below(persons as u64) as usize;
        g.insert_edge(&format!("f{i}"), &format!("p{m}"), "HAS_MODERATOR");
        edges += 1;
    }

    // ── CONTAINER_OF: Forum → Post (each post in exactly one forum) ──────────
    for i in 0..posts {
        let f = rng.next_below(forums as u64) as usize;
        g.insert_edge(&format!("f{f}"), &format!("po{i}"), "CONTAINER_OF");
        edges += 1;
    }

    // ── HAS_CREATOR: Post → Person and Comment → Person ──────────────────────
    for i in 0..posts {
        let p = rng.next_below(persons as u64) as usize;
        g.insert_edge(&format!("po{i}"), &format!("p{p}"), "HAS_CREATOR");
        edges += 1;
    }
    for i in 0..comments {
        let p = rng.next_below(persons as u64) as usize;
        g.insert_edge(&format!("c{i}"), &format!("p{p}"), "HAS_CREATOR");
        edges += 1;
    }

    // ── REPLY_OF: Comment → Post ─────────────────────────────────────────────
    for i in 0..comments {
        let po = rng.next_below(posts as u64) as usize;
        g.insert_edge(&format!("c{i}"), &format!("po{po}"), "REPLY_OF");
        edges += 1;
    }

    // ── HAS_TAG: Post → Tag and Comment → Tag (~2 tags each) ─────────────────
    for i in 0..posts {
        for _ in 0..2 {
            let t = rng.next_below(tags as u64) as usize;
            g.insert_edge(&format!("po{i}"), &format!("t{t}"), "HAS_TAG");
            edges += 1;
        }
    }
    for i in 0..comments {
        let t = rng.next_below(tags as u64) as usize;
        g.insert_edge(&format!("c{i}"), &format!("t{t}"), "HAS_TAG");
        edges += 1;
    }

    // ── HAS_TYPE: Tag → TagClass ─────────────────────────────────────────────
    for i in 0..tags {
        let tc = rng.next_below(tagclasses as u64) as usize;
        g.insert_edge(&format!("t{i}"), &format!("tc{tc}"), "HAS_TYPE");
        edges += 1;
    }

    // ── IS_SUBCLASS_OF: TagClass → TagClass (tree-ish toward tc0, no self) ────
    for i in 1..tagclasses {
        let parent = rng.next_below(i as u64) as usize; // strictly < i → acyclic
        g.insert_edge(&format!("tc{i}"), &format!("tc{parent}"), "IS_SUBCLASS_OF");
        edges += 1;
    }

    // ── IS_LOCATED_IN: Person → Place ────────────────────────────────────────
    for i in 0..persons {
        let pl = rng.next_below(places as u64) as usize;
        g.insert_edge(&format!("p{i}"), &format!("pl{pl}"), "IS_LOCATED_IN");
        edges += 1;
    }

    // ── WORK_AT: Person → Organisation (~70% of persons employed) ────────────
    for i in 0..persons {
        if rng.next_below(10) < 7 {
            let o = rng.next_below(orgs as u64) as usize;
            g.insert_edge(&format!("p{i}"), &format!("org{o}"), "WORK_AT");
            edges += 1;
        }
    }

    eprintln!("lsqb: SNB-projected graph loaded ({edges} edges, 8 labels, 11 edge types)");

    SnbGraph {
        anchor_person: "p0".to_string(),
    }
}
