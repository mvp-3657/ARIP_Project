const BASE = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000'

async function req<T>(path: string, opts?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { ...(opts?.body && !(opts.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {}), ...opts?.headers },
    ...opts,
  })
  if (!res.ok) throw new Error(`${res.status}`)
  return res.json()
}

export const api = {
  // ── Corpus (main flow) ───────────────────────
  uploadPapers: (files: File[]) => {
    const form = new FormData()
    files.forEach(f => form.append('files', f))
    return fetch(`${BASE}/corpus/upload`, { method: 'POST', body: form }).then(r => {
      if (!r.ok) throw new Error(`${r.status}`)
      return r.json()
    })
  },
  listPapers:        () => req<any>('/corpus/papers'),
  getPaperAnalysis:  (id: string) => req<any>(`/corpus/paper/${id}`),
  getOpportunities:  () => req<any>('/corpus/opportunities'),
  deletePaper:       (id: string) => req<any>(`/corpus/paper/${id}`, { method: 'DELETE' }),

  // ── Novelty ──────────────────────────────────
  scoreNovelty: (idea_text: string, domain?: string) =>
    req<any>('/novelty/score', { method: 'POST', body: JSON.stringify({ idea_text, domain }) }),

  // ── Hypothesis ───────────────────────────────
  generateHypothesis: (domain: string, gap_description: string) =>
    req<any>('/hypothesis/generate', { method: 'POST', body: JSON.stringify({ domain, gap_description, num_hypotheses: 3 }) }),
  getSession: (id: string) => req<any>(`/agents/sessions/${id}`),

  // ── Proposal ─────────────────────────────────
  generateProposal: (topic: string, domain: string) =>
    req<any>('/proposal/generate', { method: 'POST', body: JSON.stringify({ topic, domain, gap_ids: [] }) }),
  exportProposal: (id: string) =>
    fetch(`${BASE}/proposal/${id}/export`).then(r => r.text()),

  // ── Review ───────────────────────────────────
  generateReview: (text: string) =>
    req<any>('/review/generate', { method: 'POST', body: JSON.stringify({ text, input_type: 'idea' }) }),

  // ── Trends ───────────────────────────────────
  getOverview: () => req<any>('/trends/overview'),
}

export const WS_BASE = process.env.NEXT_PUBLIC_WS_URL ?? 'ws://localhost:8000'
