# Graph Visualization Implementation Plan

## Analysis of Existing Code
- `graphUtils.ts` already has `buildGraphDisplayModel()` — sorts by degree, takes top N (default 200), positions in 3-column grid. ✅ Already fixes the {x:0,y:0} issue.
- `App.tsx` already calls `/analyze-repo` → `/parse-repo` in sequence.
- No graph API call or visualization exists yet.

## Steps
1. Install `@xyflow/react` (React Flow v12, supports React 19)
2. Add graph API types and fetch function
3. Create `GraphView.tsx` component with:
   - react-flow renderer with dark theme
   - Loading state while graph fetches
   - Error handling
   - "Show more" toggle (increase subset from 200 → 500)
4. Update `App.tsx` to:
   - Call `/repo-graph/{repo_name}` after parse succeeds
   - Apply `buildGraphDisplayModel` for subset + layout
   - Show GraphView below existing summary stats
5. Add graph CSS styles matching dark theme