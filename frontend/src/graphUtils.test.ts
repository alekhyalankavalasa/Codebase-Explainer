import { buildGraphDisplayModel, type GraphNode } from './graphUtils'

export function runTest() {
  const nodes: GraphNode[] = Array.from({ length: 6 }, (_, index) => ({
    id: `node-${index}`,
    data: { label: `Node ${index}`, function: `func_${index}`, file_path: `file_${index}.py` },
    position: { x: 0, y: 0 },
  }))

  const edges = [
    { id: 'e-0', source: 'node-0', target: 'node-1', label: 'calls' },
    { id: 'e-1', source: 'node-1', target: 'node-2', label: 'calls' },
    { id: 'e-2', source: 'node-2', target: 'node-3', label: 'calls' },
    { id: 'e-3', source: 'node-3', target: 'node-4', label: 'calls' },
    { id: 'e-4', source: 'node-4', target: 'node-5', label: 'calls' },
  ]

  const result = buildGraphDisplayModel(nodes, edges, { maxNodes: 4, maxEdges: 10 })
  console.log('[TEST] nodes count:', result.nodes.length)
}

