export type GraphNode = {
  id: string
  data: {
    label: string
    function: string
    file_path: string
  }
  position: { x: number; y: number }
}

export type GraphEdge = {
  id: string
  source: string
  target: string
  label: string
}

export type GraphDisplayModel = {
  nodes: GraphNode[]
  edges: GraphEdge[]
}

type BuildGraphDisplayModelOptions = {
  maxNodes?: number
  maxEdges?: number
  nodeSpacingX?: number
  nodeSpacingY?: number
}

export function buildGraphDisplayModel(
  nodes: GraphNode[],
  edges: GraphEdge[],
  options: BuildGraphDisplayModelOptions = {},
): GraphDisplayModel {
  const maxNodes = options.maxNodes ?? 200
  const maxEdges = options.maxEdges ?? 400
  const nodeSpacingX = options.nodeSpacingX ?? 260
  const nodeSpacingY = options.nodeSpacingY ?? 180

  const nodeIds = new Set(nodes.map((node) => node.id))
  const validEdges = edges.filter((edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target))

  const degreeMap = new Map<string, number>()
  for (const node of nodes) {
    degreeMap.set(node.id, 0)
  }

  for (const edge of validEdges) {
    degreeMap.set(edge.source, (degreeMap.get(edge.source) ?? 0) + 1)
    degreeMap.set(edge.target, (degreeMap.get(edge.target) ?? 0) + 1)
  }

  const rankedNodes = [...nodes].sort((left, right) => {
    const leftDegree = degreeMap.get(left.id) ?? 0
    const rightDegree = degreeMap.get(right.id) ?? 0
    return rightDegree - leftDegree || left.data.label.localeCompare(right.data.label)
  })

  const selectedNodeIds = new Set(rankedNodes.slice(0, maxNodes).map((node) => node.id))
  const selectedNodes = rankedNodes.slice(0, maxNodes).map((node) => ({ ...node, position: { x: 0, y: 0 } }))
  const selectedEdges = validEdges.filter((edge) => selectedNodeIds.has(edge.source) && selectedNodeIds.has(edge.target)).slice(0, maxEdges)

  const positionedNodes = selectedNodes.map((node, index) => ({
    ...node,
    position: {
      x: (index % 3) * nodeSpacingX,
      y: Math.floor(index / 3) * nodeSpacingY,
    },
  }))

  const positionedEdges = selectedEdges.map((edge) => ({ ...edge }))

  return {
    nodes: positionedNodes,
    edges: positionedEdges,
  }
}
