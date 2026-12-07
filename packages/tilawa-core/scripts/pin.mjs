/**
 * The engine commit this package ships (scripts/sync-engine.mjs) and is parity-tested against: a commit on this
 * repo's main (packages/core, packages/sdk). Bumping it is the deliberate step that promotes engine changes into
 * the SDK. REPO is recorded in src/engine/SOURCE.json (shipped in dist); it names where the pinned commit was
 * first published and becomes "github.com/yazinsai/tilawa" at the next promotion.
 */
export const REPO = "github.com/YusufYacoobali/tilawa-ai";
export const COMMIT = "034e06f0b1e9766f8e6887975d9cf9b8e7162ff7";
