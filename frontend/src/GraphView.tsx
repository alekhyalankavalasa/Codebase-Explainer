import { useCallback, useMemo, useState, useEffect } from 'react'
import {
  ReactFlow,
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  Handle,
  Position,
  type Node,
  type Edge,
  type NodeTypes,
  MarkerType,
  useReactFlow,
  ReactFlowProvider,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import dagre from 'dagre'
import { buildGraphDisplayModel, type GraphNode, type GraphEdge } from './graphUtils'

/* ------------------------------------------------------------------ */
/*  Types                                                             */
/* ------------------------------------------------------------------ */

export type RepoGraphResponse = {
  repo_name: string
  nodes: GraphNode[]
  edges: GraphEdge[]
}

type GraphViewProps = {
  repoName: string
  graph: RepoGraphResponse
  onBack?: () => void
}

/* ------------------------------------------------------------------ */
/*  Dagre layout helper                                               */
/* ------------------------------------------------------------------ */

const DAGRE_THRESHOLD = 300

function applyDagreLayout(
  nodes: GraphNode[],
  edges: GraphEdge[],
): { nodes: GraphNode[]; edges: GraphEdge[] } {
  const isSmallGraph = nodes.length <= 50
  console.log('[DEBUG] applyDagreLayout called with', nodes.length, 'nodes,', edges.length, 'edges, isSmallGraph:', isSmallGraph)
  const g = new dagre.graphlib.Graph()
  g.setDefaultEdgeLabel(() => ({}))
  g.setGraph({
    rankdir: 'TB',
    nodesep: isSmallGraph ? 50 : 70,
    ranksep: isSmallGraph ? 75 : 105,
    marginx: isSmallGraph ? 40 : 60,
    marginy: isSmallGraph ? 40 : 60,
  })

  for (const node of nodes) {
    g.setNode(node.id, { width: 220, height: 64 })
  }
  for (const edge of edges) {
    g.setEdge(edge.source, edge.target)
  }

  dagre.layout(g)

  const positionedNodes = nodes.map((node) => {
    const dagreNode = g.node(node.id)
    return {
      ...node,
      position: {
        x: dagreNode.x - dagreNode.width / 2,
        y: dagreNode.y - dagreNode.height / 2,
      },
    }
  })

  return { nodes: positionedNodes, edges }
}

/* ------------------------------------------------------------------ */
/*  Label disambiguation                                               */
/* ------------------------------------------------------------------ */

function disambiguateLabels(nodes: GraphNode[]): GraphNode[] {
  const countMap = new Map<string, { count: number; seen: number }>()
  for (const n of nodes) {
    const key = `${n.data.function}|||${n.data.file_path}`
    const entry = countMap.get(key)
    if (entry) {
      entry.count++
    } else {
      countMap.set(key, { count: 1, seen: 0 })
    }
  }

  return nodes.map((n) => {
    const key = `${n.data.function}|||${n.data.file_path}`
    const entry = countMap.get(key)!
    if (entry.count <= 1) return n
    entry.seen++
    return {
      ...n,
      data: {
        ...n.data,
        label: `${n.data.function} #${entry.seen}`,
      },
    }
  })
}

/* ------------------------------------------------------------------ */
/*  Custom node component with React Flow Handles & Hover Context     */
/* ------------------------------------------------------------------ */

function FunctionNode({
  data,
  selected,
}: {
  data: {
    label: string
    file_path: string
    calls?: string[]
    calledBy?: string[]
    isIsolated?: boolean
  }
  selected?: boolean
}) {
  const [isHovered, setIsHovered] = useState(false)
  const fileName = data.file_path.split('/').pop() ?? data.file_path
  const callsList = data.calls ?? []
  const calledByList = data.calledBy ?? []
  const isIsolated = data.isIsolated ?? (callsList.length === 0 && calledByList.length === 0)

  return (
    <div
      className={`graph-node ${selected ? 'graph-node--selected' : ''} ${isIsolated ? 'graph-node--isolated' : ''}`}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
    >
      <Handle type="target" position={Position.Top} className="graph-handle graph-handle-target" />
      
      <div className="graph-node-content">
        <div className="graph-node-header">
          <strong className="graph-node-title">{data.label}</strong>
          {isIsolated && <span className="graph-node-isolated-tag" title="Implicit dunder method or no internal calls">Implicit</span>}
        </div>
        <span className="graph-node-subtitle">{fileName}</span>
      </div>

      <Handle type="source" position={Position.Bottom} className="graph-handle graph-handle-source" />

      {isHovered && (
        <div className="graph-node-tooltip">
          <div className="tooltip-header">
            <strong>{data.label}</strong>
            <span className="tooltip-path">{data.file_path}</span>
          </div>

          <div className="tooltip-section">
            <span className="tooltip-label">Calls ({callsList.length}):</span>
            <p className="tooltip-value">
              {callsList.length > 0 ? callsList.join(', ') : 'None (or implicit operator call)'}
            </p>
          </div>

          <div className="tooltip-section">
            <span className="tooltip-label">Called By ({calledByList.length}):</span>
            <p className="tooltip-value">
              {calledByList.length > 0 ? calledByList.join(', ') : 'None (or implicit operator call)'}
            </p>
          </div>
        </div>
      )}
    </div>
  )
}

const nodeTypes: NodeTypes = {
  functionNode: FunctionNode,
}

/* ------------------------------------------------------------------ */
/*  Inner component (needs ReactFlowProvider context)                  */
/* ------------------------------------------------------------------ */

function GraphInner({ repoName, graph, onBack }: GraphViewProps) {
  const [maxNodes, setMaxNodes] = useState(200)
  const [clickedNode, setClickedNode] = useState<{ id: string; label: string; filePath: string } | null>(null)
  const { fitView } = useReactFlow()

  const allNodes = graph.nodes
  const allEdges = graph.edges
  const nodeCount = allNodes.length
  const edgeCount = allEdges.length

  const useDagre = nodeCount <= DAGRE_THRESHOLD

  const displayModel = useMemo(() => {
    const raw = buildGraphDisplayModel(allNodes, allEdges, { maxNodes })
    const disambiguated = disambiguateLabels(raw.nodes)
    console.log('[DEBUG] displayModel: allNodes=%d, allEdges=%d, maxNodes=%d, useDagre=%s, afterBuildModel=nodes=%d, edges=%d, afterDisambig=nodes=%d',
      allNodes.length, allEdges.length, maxNodes, useDagre, raw.nodes.length, raw.edges.length, disambiguated.length)
    if (useDagre && disambiguated.length > 0) {
      const result = applyDagreLayout(disambiguated, raw.edges)
      console.log('[DEBUG] after dagre: nodes=%d, edges=%d', result.nodes.length, result.edges.length)
      console.log('[DEBUG] first node position:', result.nodes[0]?.position)
      return result
    }
    return { nodes: disambiguated, edges: raw.edges }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [allNodes, allEdges, maxNodes, useDagre])

  const nodeConnectionsMap = useMemo(() => {
    const map = new Map<string, { calls: string[]; calledBy: string[]; isIsolated: boolean }>()
    const nodeLabelMap = new Map<string, string>()
    for (const n of displayModel.nodes) {
      nodeLabelMap.set(n.id, n.data.label)
    }

    for (const n of displayModel.nodes) {
      const outgoing = displayModel.edges.filter((e) => e.source === n.id)
      const incoming = displayModel.edges.filter((e) => e.target === n.id)

      const calls = Array.from(new Set(outgoing.map((e) => e.label)))
      const callerNodeIds = new Set(incoming.map((e) => e.source))
      const calledBy = Array.from(callerNodeIds).map((id) => nodeLabelMap.get(id) ?? id)

      map.set(n.id, {
        calls,
        calledBy,
        isIsolated: outgoing.length === 0 && incoming.length === 0,
      })
    }
    return map
  }, [displayModel.nodes, displayModel.edges])

  const reactFlowNodes: Node[] = useMemo(
    () =>
      displayModel.nodes.map((n, i) => {
        const conn = nodeConnectionsMap.get(n.id) ?? { calls: [], calledBy: [], isIsolated: false }
        return {
          id: n.id,
          type: 'functionNode' as const,
          position: n.position,
          data: {
            label: n.data.label,
            file_path: n.data.file_path,
            calls: conn.calls,
            calledBy: conn.calledBy,
            isIsolated: conn.isIsolated,
          },
          zIndex: i,
        }
      }),
    [displayModel.nodes, nodeConnectionsMap],
  )

  const reactFlowEdges: Edge[] = useMemo(
    () => {
      const result = displayModel.edges.map((e) => ({
        id: e.id,
        source: e.source,
        target: e.target,
        type: 'smoothstep',
        label: e.label,
        animated: true,
        style: {
          stroke: '#8b5cf6',
          strokeWidth: 2.2,
          opacity: 0.9,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          width: 14,
          height: 14,
          color: '#8b5cf6',
        },
        labelStyle: {
          fill: '#c4b5fd',
          fontSize: 10,
          fontWeight: 600,
        },
        labelBgStyle: { fill: '#090d16', fillOpacity: 0.92 },
        labelBgPadding: [6, 3] as [number, number],
        labelBgBorderRadius: 4,
      }))
      console.log('[DEBUG] reactFlowEdges count:', result.length)
      if (result.length > 0) {
        console.log('[DEBUG] first edge:', JSON.stringify(result[0]))
        console.log('[DEBUG] sample edge source/target matches node IDs?',
          'source exists:', displayModel.nodes.some((n: GraphNode) => n.id === result[0].source),
          'target exists:', displayModel.nodes.some((n: GraphNode) => n.id === result[0].target))
      }
      return result
    },
    [displayModel.edges, displayModel.nodes],
  )

  // Auto-fit on layout or node updates
  useEffect(() => {
    if (reactFlowNodes.length === 0) return
    const timer = setTimeout(() => {
      fitView({ duration: 400, padding: 0.10 })
    }, 80)
    return () => clearTimeout(timer)
  }, [reactFlowNodes.length, displayModel, fitView])

  const handleShowMore = useCallback(() => {
    setMaxNodes((prev) => Math.min(prev + 300, allNodes.length))
  }, [allNodes.length])

  const onNodeClick = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      setClickedNode({
        id: node.id,
        label: (node.data as { label: string }).label,
        filePath: (node.data as { file_path: string }).file_path,
      })
    },
    [],
  )

  const closeDetailPanel = useCallback(() => {
    setClickedNode(null)
  }, [])

  /* ---- Render ---- */

  if (reactFlowNodes.length === 0) {
    return (
      <div className="graph-fullscreen-wrapper">
        <header className="graph-fullscreen-header">
          {onBack && (
            <button type="button" className="graph-back-btn" onClick={onBack}>
              ← Back to Analysis
            </button>
          )}
          <h2>Call Graph Explorer</h2>
        </header>
        <div className="graph-empty" style={{ margin: 'auto' }}>
          <div className="graph-empty-icon">📊</div>
          <h3>No Graph Data</h3>
          <p>No internal function calls were detected in this repository.</p>
        </div>
      </div>
    )
  }

  return (
    <div className="graph-fullscreen-wrapper">
      <header className="graph-fullscreen-header">
        <div className="graph-header-left">
          {onBack && (
            <button type="button" className="graph-back-btn" onClick={onBack}>
              ← Back to Analysis
            </button>
          )}
          <div className="graph-title-group">
            <span className="graph-eyebrow">Architecture Graph</span>
            <h2 className="graph-repo-title">{repoName}</h2>
          </div>
        </div>

        <div className="graph-header-right">
          <button
            type="button"
            className="graph-action-btn"
            onClick={() => fitView({ duration: 350, padding: 0.10 })}
            title="Recenter and fit graph to view"
          >
            🎯 Fit View
          </button>

          <p className="graph-stats">
            <strong>{displayModel.nodes.length}</strong> of {nodeCount} nodes ·{' '}
            <strong>{displayModel.edges.length}</strong> of {edgeCount} edges
          </p>
          <span className="graph-badge">{useDagre ? 'Dagre layout' : 'Grid layout'}</span>

          {allNodes.length > maxNodes && (
            <button type="button" className="graph-show-more" onClick={handleShowMore}>
              +300 Nodes ({allNodes.length - maxNodes} hidden)
            </button>
          )}
        </div>
      </header>

      <div className="graph-fullscreen-canvas">
        <ReactFlow
          nodes={reactFlowNodes}
          edges={reactFlowEdges}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.10 }}
          minZoom={0.02}
          maxZoom={3}
          colorMode="dark"
          attributionPosition="bottom-left"
          onNodeClick={onNodeClick}
          deleteKeyCode={null}
          multiSelectionKeyCode={null}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={true}
          panOnDrag={true}
          panOnScroll={false}
          zoomOnScroll={true}
          zoomOnPinch={true}
          zoomOnDoubleClick={false}
          preventScrolling={true}
          translateExtent={[
            [-Infinity, -Infinity],
            [Infinity, Infinity],
          ]}
          nodeExtent={[
            [-Infinity, -Infinity],
            [Infinity, Infinity],
          ]}
        >
          <Background variant={BackgroundVariant.Dots} gap={24} size={1.2} color="rgba(148, 163, 184, 0.15)" />
          <Controls showInteractive={true} className="graph-controls" />
          <MiniMap
            nodeStrokeColor="#8b5cf6"
            nodeColor="rgba(139, 92, 246, 0.3)"
            maskColor="rgba(3, 7, 18, 0.85)"
            style={{
              background: '#090d16',
              border: '1px solid rgba(148, 163, 184, 0.15)',
              borderRadius: 8,
            }}
          />
        </ReactFlow>

        {clickedNode && (
          <div className="graph-detail-panel">
            <button
              type="button"
              className="graph-detail-close"
              onClick={closeDetailPanel}
              aria-label="Close detail panel"
            >
              ✕
            </button>
            <div className="graph-detail-tag">Selected Function</div>
            <strong>{clickedNode.label}</strong>
            <span className="graph-detail-path">{clickedNode.filePath}</span>
          </div>
        )}
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/*  Public wrapper (provides ReactFlowProvider)                        */
/* ------------------------------------------------------------------ */

export default function GraphView(props: GraphViewProps) {
  return (
    <ReactFlowProvider>
      <GraphInner {...props} />
    </ReactFlowProvider>
  )
}
