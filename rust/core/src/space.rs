//! Whether a stored vector space still matches the model writing to it.
//!
//! [`EmbeddingProvider::name`] reports a recipe — the model, its fingerprint
//! where there is a file to fingerprint, the dimensions, and how a query is
//! marked apart from a document. A set of stored vectors was made by one
//! recipe, and vectors made by two different recipes are not comparable: they
//! sit in different regions of the space, so a search finds the wrong things
//! and nothing errors.
//!
//! The dimension check does not catch this. Two models of the same size are
//! the swap this exists for.
//!
//! WHY THIS IS HERE and not in each product. kumbukumbu-asmis had the whole mechanism,
//! and well: adopt on first sight, accept a match, re-baseline only when asked,
//! refuse otherwise. kumbukumbu-rag had none. Copying four branches into a second
//! product is how the two drift — and the subtle branch is the first one, where
//! adopting beats refusing because a deployment predating the guard has
//! vectors already indexed and no recorded recipe to compare.
//!
//! So the DECISION lives here, once, beside the thing that produces the
//! identity it decides on. Storage does not: kumbukumbu-asmis keeps its record in a
//! Postgres table keyed by tenant, app and space, kumbukumbu-rag in its Qdrant
//! collection. Each reads its own record, calls [`decide`], and turns the
//! verdict into its own write and its own error.
//!
//! [`EmbeddingProvider::name`]: crate::EmbeddingProvider::name

/// What to do about a space whose recorded recipe has just been compared with
/// the running one.
///
/// `#[non_exhaustive]`: a fifth outcome is plausible — a recipe that differs
/// only in its marking could in principle be re-marked rather than re-embedded
/// — and adding it should not break a caller's `match`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceVerdict {
    /// Nothing was recorded for this space. Adopt the running recipe as its
    /// baseline and write it down.
    ///
    /// Adopting, not refusing. A space with no record is either new — nothing
    /// to be incompatible with — or older than the guard, with vectors already
    /// indexed under a recipe nobody wrote down. Refusing the second case
    /// would stop a deployment that had been working, to protect it from a
    /// mismatch nobody can demonstrate.
    Adopt,
    /// The recorded recipe and the running one agree. Nothing to do.
    Matches,
    /// They differ, and the operator asked for the record to be moved.
    ///
    /// The vectors already stored were written by `previous` and are NOT
    /// comparable to what the running recipe produces. A caller acting on this
    /// should say so loudly: the index needs re-embedding.
    Rebaseline {
        /// The recipe the space was built with.
        previous: String,
    },
}

/// A space built by one recipe, about to be written by another.
///
/// Carries both so a refusal can name them. The two strings are what
/// `EmbeddingProvider::name()` returned, then and now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceMismatch {
    /// What the space was built with.
    pub recorded: String,
    /// What is running now.
    pub running: String,
}

impl SpaceMismatch {
    /// A sentence a caller can put in its own error, so the two products say
    /// the same thing about the same situation.
    pub fn explain(&self) -> String {
        format!(
            "this vector space was built with {} and the running model is {}. \
             Vectors made by the two are not comparable — they sit in different \
             regions of the space, so a search returns the wrong neighbours and \
             nothing fails. Re-embed the space, or set the re-baseline variable \
             to adopt the new model and accept that the stored vectors are stale",
            self.recorded, self.running
        )
    }
}

/// Compare a space's recorded recipe with the running one.
///
/// Pure: no storage, no product vocabulary, no environment. The caller reads
/// its own record, passes `rebaseline` from wherever it takes that decision,
/// and maps the verdict onto its own write and its own error type.
pub fn decide(
    recorded: Option<&str>,
    running: &str,
    rebaseline: bool,
) -> Result<SpaceVerdict, SpaceMismatch> {
    match recorded {
        None => Ok(SpaceVerdict::Adopt),
        Some(r) if r == running => Ok(SpaceVerdict::Matches),
        Some(r) if rebaseline => Ok(SpaceVerdict::Rebaseline {
            previous: r.to_string(),
        }),
        Some(r) => Err(SpaceMismatch {
            recorded: r.to_string(),
            running: running.to_string(),
        }),
    }
}

/// Read a re-baseline switch from the environment.
///
/// The variable name is the caller's, because it belongs to the product an
/// operator is configuring. `1`, `true` and `yes` turn it on, in any case, with
/// surrounding space forgiven — this is read from a deployment's environment,
/// where all three arrive.
pub fn rebaseline_requested(var: &str) -> bool {
    std::env::var(var)
        .map(|v| {
            let v = v.trim().to_ascii_lowercase();
            v == "1" || v == "true" || v == "yes"
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_space_with_no_record_is_adopted_not_refused() {
        // The branch that matters: a deployment older than the guard has
        // vectors and no record, and refusing would stop something that works.
        assert_eq!(
            decide(None, "onnx:minilm@ab12/sym", false),
            Ok(SpaceVerdict::Adopt)
        );
        assert_eq!(decide(None, "anything", true), Ok(SpaceVerdict::Adopt));
    }

    #[test]
    fn the_same_recipe_passes() {
        let r = "onnx:minilm@ab12/sym";
        assert_eq!(decide(Some(r), r, false), Ok(SpaceVerdict::Matches));
    }

    #[test]
    fn a_different_recipe_is_refused_and_the_refusal_names_both() {
        let refused = decide(
            Some("onnx:minilm@ab12/sym"),
            "onnx:e5@cd34/pre(passage: |query: )",
            false,
        )
        .expect_err("two recipes, one space");

        assert_eq!(refused.recorded, "onnx:minilm@ab12/sym");
        assert_eq!(refused.running, "onnx:e5@cd34/pre(passage: |query: )");
        let said = refused.explain();
        assert!(said.contains("not comparable"), "{said}");
        assert!(said.contains("onnx:minilm@ab12/sym"), "{said}");
        assert!(said.contains("onnx:e5@cd34"), "{said}");
    }

    #[test]
    fn a_marking_change_alone_is_a_mismatch() {
        // Same model, same fingerprint, different marking. The vectors differ,
        // and this is the case a dimension check cannot see at all.
        let before = "onnx:e5@cd34/sym";
        let after = "onnx:e5@cd34/pre(passage: |query: )";

        assert!(decide(Some(before), after, false).is_err());
    }

    #[test]
    fn a_rebaseline_is_only_granted_when_asked_and_reports_what_it_replaced() {
        let before = "onnx:minilm@ab12/sym";
        let after = "remote:https://api.mistral.ai/mistral-embed@1024";

        assert!(decide(Some(before), after, false).is_err());
        assert_eq!(
            decide(Some(before), after, true),
            Ok(SpaceVerdict::Rebaseline {
                previous: before.to_string()
            })
        );
    }

    #[test]
    fn the_switch_reads_the_spellings_a_deployment_actually_writes() {
        let var = "KK_EMBEDDINGS_TEST_REBASELINE_SWITCH";

        assert!(!rebaseline_requested(var), "unset must be off");
        for on in ["1", "true", "TRUE", " yes\n"] {
            std::env::set_var(var, on);
            assert!(rebaseline_requested(var), "{on:?} should turn it on");
        }
        for off in ["0", "false", "no", ""] {
            std::env::set_var(var, off);
            assert!(!rebaseline_requested(var), "{off:?} should leave it off");
        }
        std::env::remove_var(var);
    }
}
