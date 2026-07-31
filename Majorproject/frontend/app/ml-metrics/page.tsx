'use client';

import { useEffect, useState } from 'react';

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

// ── Static model cards ──────────────────────────────────────────────────────
const STATIC_MODELS = [
  {
    phase: 'Phase 1', name: 'SciBERT NER', icon: '🏷️', color: '#6366f1',
    dataset: 'SciERC — 500 papers · 8,094 gold entities',
    status: 'trained' as const,
    metrics: [
      { label: 'micro F1',   value: '0.60', highlight: true },
      { label: 'Precision',  value: '0.56' },
      { label: 'Recall',     value: '0.63' },
      { label: 'Method F1',  value: '0.70', highlight: true },
      { label: 'Sentences',  value: '1,858' },
      { label: 'Epochs',     value: '5' },
    ],
    checkpoint: 'scibert_ner/checkpoint-585',
    improvement: '+0.60 F1 vs regex (0.00)',
  },
  {
    phase: 'Phase 2', name: 'SciBERT RE', icon: '🔗', color: '#8b5cf6',
    dataset: 'SciERC — 15,378 relation pairs · 7 types',
    status: 'trained' as const,
    metrics: [
      { label: 'macro F1',   value: '0.67', highlight: true },
      { label: 'Accuracy',   value: '0.879', highlight: true },
      { label: 'Precision',  value: '0.696' },
      { label: 'Recall',     value: '0.664' },
      { label: 'USED-FOR F1',value: '0.669' },
      { label: 'Epochs',     value: '4' },
    ],
    checkpoint: 'scibert_re/model.safetensors',
    improvement: '+0.67 F1 vs trigger-words (0.00)',
  },
  {
    phase: 'Phase 4', name: 'GraphSAGE (Synthetic)', icon: '🕸️', color: '#10b981',
    dataset: 'Synthetic KG — 500 random nodes · 38 random features',
    status: 'trained' as const,
    metrics: [
      { label: 'ROC-AUC', value: '0.9214', highlight: true },
      { label: 'F1 Score', value: '0.857', highlight: true },
      { label: 'Precision',value: '0.857' },
      { label: 'Recall',   value: '0.857' },
      { label: 'Nodes',    value: '500' },
      { label: 'Features', value: '38-dim random' },
    ],
    checkpoint: 'graphsage/graphsage_model.pth',
    improvement: '+0.42 AUC vs set-difference (0.50)',
  },
  {
    phase: 'Phase 4★', name: 'GraphSAGE (Real KG)', icon: '🌐', color: '#06b6d4',
    dataset: 'SciERC 500 real papers · sentence-transformer features',
    status: 'training' as const,
    metrics: [
      { label: 'Source',   value: 'Real SciERC', highlight: true },
      { label: 'Nodes',    value: 'Building…',   highlight: true },
      { label: 'Features', value: 'MiniLM-L6 → PCA-64' },
      { label: 'Status',   value: 'Training…' },
    ],
    checkpoint: 'graphsage/graphsage_model_real.pth',
    improvement: 'Real entity names in gap descriptions',
  },
  {
    phase: 'Phase 5', name: 'XGBoost Novelty', icon: '⚡', color: '#f59e0b',
    dataset: '3,000 samples · 6 engineered features',
    status: 'trained' as const,
    metrics: [
      { label: 'ROC-AUC',  value: '0.9406', highlight: true },
      { label: 'F1 Score', value: '0.924',  highlight: true },
      { label: 'Accuracy', value: '0.929' },
      { label: 'Precision',value: '0.920' },
      { label: 'Recall',   value: '0.929' },
      { label: 'Samples',  value: '3,000' },
    ],
    checkpoint: 'xgboost/xgboost_novelty.pkl',
    improvement: '+0.36 AUC vs cosine threshold (0.58)',
  },
];

const COMPARISON = [
  { component: 'Entity Extraction',   baseline: 'Regex (F1=0.00)',              proposed: 'SciBERT-SciERC',             metric: 'F1 = 0.60',  delta: '+0.60', color: '#6366f1' },
  { component: 'Relation Extraction', baseline: 'Trigger words (F1=0.00)',      proposed: 'SciBERT-SciERC RE',          metric: 'F1 = 0.67',  delta: '+0.67', color: '#8b5cf6' },
  { component: 'Gap Detection (Syn)', baseline: 'Set-difference (AUC=0.50)',    proposed: 'GraphSAGE Synthetic',        metric: 'AUC = 0.92', delta: '+0.42', color: '#10b981' },
  { component: 'Gap Detection (Real)',baseline: 'Set-difference (AUC=0.50)',    proposed: 'GraphSAGE Real KG 🌐',       metric: 'Training…',  delta: 'TBD',   color: '#06b6d4' },
  { component: 'Novelty Scoring',     baseline: 'Cosine threshold (AUC=0.58)', proposed: 'XGBoost 6-feature',          metric: 'AUC = 0.94', delta: '+0.36', color: '#f59e0b' },
];

// ── Status badge ─────────────────────────────────────────────────────────────
function StatusBadge({ s }: { s: 'trained' | 'training' | 'pending' }) {
  const cfg = {
    trained:  { bg: 'rgba(16,185,129,.15)', color: '#10b981', text: '✅ Trained' },
    training: { bg: 'rgba(6,182,212,.15)',   color: '#06b6d4', text: '🔄 Training' },
    pending:  { bg: 'rgba(156,163,175,.15)', color: '#9ca3af', text: '⏳ Pending' },
  }[s];
  return (
    <span style={{ background: cfg.bg, color: cfg.color, padding: '3px 10px', borderRadius: 20, fontSize: 12, fontWeight: 600 }}>
      {cfg.text}
    </span>
  );
}

// ── Main page ─────────────────────────────────────────────────────────────────
export default function MLMetricsPage() {
  const [status,      setStatus]      = useState<any>(null);
  const [nerMetrics,  setNerMetrics]  = useState<any>(null);
  const [xgbMetrics,  setXgbMetrics]  = useState<any>(null);
  const [gsMetrics,   setGsMetrics]   = useState<any>(null);
  const [gsRealMetrics, setGsRealM]   = useState<any>(null);
  const [kgStats,     setKgStats]     = useState<any>(null);
  const [tab,         setTab]         = useState<'overview'|'models'|'realkg'|'compare'|'live'>('overview');
  const [liveText,    setLiveText]    = useState('We fine-tuned BERT on SQuAD and achieved state-of-the-art F1 score on reading comprehension.');
  const [liveResult,  setLiveResult]  = useState<any>(null);
  const [liveLoading, setLiveLoading] = useState(false);

  useEffect(() => {
    const load = async () => {
      const results = await Promise.allSettled([
        fetch(`${API}/ml/status`).then(r => r.json()),
        fetch(`${API}/ml/ner/metrics`).then(r => r.json()),
        fetch(`${API}/ml/xgboost/metrics`).then(r => r.json()),
        fetch(`${API}/ml/graphsage/metrics`).then(r => r.json()),
        fetch(`${API}/ml/graphsage/real-metrics`).then(r => r.json()),
      ]);
      if (results[0].status === 'fulfilled') setStatus(results[0].value);
      if (results[1].status === 'fulfilled') setNerMetrics(results[1].value);
      if (results[2].status === 'fulfilled') setXgbMetrics(results[2].value);
      if (results[3].status === 'fulfilled') setGsMetrics(results[3].value);
      if (results[4].status === 'fulfilled') {
        const d = results[4].value;
        if (!d?.status) { setGsRealM(d); }
      }
    };
    load();
  }, []);

  // Poll kg_stats from backend
  useEffect(() => {
    fetch(`${API}/ml/status`)
      .then(r => r.json())
      .then(d => setKgStats(d))
      .catch(() => {});
  }, []);

  const runNER = async () => {
    setLiveLoading(true); setLiveResult(null);
    try {
      const r = await fetch(`${API}/ml/ner/predict`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: liveText }),
      });
      setLiveResult(await r.json());
    } catch (e: any) { setLiveResult({ error: e.message }); }
    setLiveLoading(false);
  };

  const TABS = ['overview','models','realkg','compare','live'] as const;
  const TAB_LABELS: Record<string,string> = {
    overview: 'Overview', models: 'Per-Class Metrics',
    realkg: '🌐 Real KG', compare: 'Comparison', live: '⚡ Live Inference',
  };

  return (
    <div style={{ minHeight: '100vh', background: '#0a0a0f', color: '#e2e8f0', fontFamily: 'Inter,sans-serif', padding: '40px 32px' }}>
      <div style={{ maxWidth: 1200, margin: '0 auto' }}>

        {/* Header */}
        <div style={{ marginBottom: 36 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 16, marginBottom: 16 }}>
            <div style={{ width: 48, height: 48, background: 'linear-gradient(135deg,#6366f1,#8b5cf6)', borderRadius: 14, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 22 }}>🧪</div>
            <div>
              <h1 style={{ margin: 0, fontSize: 26, fontWeight: 700, background: 'linear-gradient(90deg,#6366f1,#06b6d4)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' }}>
                ML Research Evidence
              </h1>
              <p style={{ margin: 0, color: '#64748b', fontSize: 13 }}>
                {status?.real_kg_ready ? '🌐 Real KG active — gaps use real SciERC entity names' : '5 trained models — zero heuristics in production'}
              </p>
            </div>
            {status?.real_kg_ready && (
              <span style={{ marginLeft: 'auto', background: 'rgba(6,182,212,.15)', border: '1px solid rgba(6,182,212,.3)', color: '#06b6d4', padding: '6px 14px', borderRadius: 20, fontSize: 13, fontWeight: 600 }}>
                🌐 Real KG Online
              </span>
            )}
          </div>

          {/* Summary stats */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5,1fr)', gap: 14 }}>
            {[
              { label: 'NER F1',          value: '0.60',  icon: '🏷️', color: '#6366f1' },
              { label: 'RE F1',            value: '0.67',  icon: '🔗', color: '#8b5cf6' },
              { label: 'GraphSAGE AUC',    value: gsRealMetrics?.test_roc_auc ? gsRealMetrics.test_roc_auc.toFixed(4) : '0.9214', icon: '🌐', color: '#06b6d4' },
              { label: 'XGBoost AUC',      value: '0.9406',icon: '⚡', color: '#f59e0b' },
              { label: 'Real KG Nodes',    value: gsRealMetrics?.n_nodes ? gsRealMetrics.n_nodes.toLocaleString() : '…',  icon: '🕸️', color: '#10b981' },
            ].map(s => (
              <div key={s.label} style={{ background: 'rgba(255,255,255,.04)', border: '1px solid rgba(255,255,255,.08)', borderRadius: 14, padding: '16px 18px' }}>
                <div style={{ fontSize: 20, marginBottom: 6 }}>{s.icon}</div>
                <div style={{ fontSize: 22, fontWeight: 700, color: s.color }}>{s.value}</div>
                <div style={{ fontSize: 12, color: '#64748b', marginTop: 3 }}>{s.label}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Tabs */}
        <div style={{ display: 'flex', gap: 4, marginBottom: 28, borderBottom: '1px solid rgba(255,255,255,.08)' }}>
          {TABS.map(t => (
            <button key={t} onClick={() => setTab(t)} style={{
              background: tab === t ? 'rgba(99,102,241,.15)' : 'transparent',
              border: 'none', borderBottom: tab === t ? '2px solid #6366f1' : '2px solid transparent',
              color: tab === t ? '#6366f1' : '#64748b', padding: '10px 18px',
              cursor: 'pointer', fontWeight: 600, fontSize: 13, transition: 'all .2s',
            }}>{TAB_LABELS[t]}</button>
          ))}
        </div>

        {/* OVERVIEW */}
        {tab === 'overview' && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2,1fr)', gap: 18 }}>
            {STATIC_MODELS.map(m => (
              <div key={m.name} style={{ background: 'rgba(255,255,255,.04)', border: `1px solid ${m.color}33`, borderRadius: 18, padding: 22, position: 'relative', overflow: 'hidden' }}>
                <div style={{ position: 'absolute', top: 0, right: 0, width: 100, height: 100, background: `radial-gradient(circle,${m.color}12,transparent 70%)` }} />
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 14 }}>
                  <div>
                    <div style={{ fontSize: 11, color: '#64748b', fontWeight: 600, textTransform: 'uppercase', letterSpacing: 1 }}>{m.phase}</div>
                    <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>{m.icon} {m.name}</div>
                    <div style={{ fontSize: 12, color: '#475569', marginTop: 3 }}>{m.dataset}</div>
                  </div>
                  <StatusBadge s={m.status} />
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 8, marginBottom: 12 }}>
                  {m.metrics.map(mt => (
                    <div key={mt.label} style={{ background: mt.highlight ? `${m.color}18` : 'rgba(255,255,255,.04)', border: mt.highlight ? `1px solid ${m.color}35` : 'none', borderRadius: 8, padding: '7px 9px' }}>
                      <div style={{ fontSize: 15, fontWeight: 700, color: mt.highlight ? m.color : '#cbd5e1' }}>{mt.value}</div>
                      <div style={{ fontSize: 11, color: '#64748b' }}>{mt.label}</div>
                    </div>
                  ))}
                </div>
                <div style={{ background: `${m.color}0e`, border: `1px solid ${m.color}28`, borderRadius: 8, padding: '7px 11px', fontSize: 12 }}>
                  <span style={{ color: m.color, fontWeight: 600 }}>↑ </span>
                  <span style={{ color: '#94a3b8' }}>{m.improvement}</span>
                </div>
                <div style={{ marginTop: 8, fontSize: 11, color: '#334155', fontFamily: 'monospace' }}>{m.checkpoint}</div>
              </div>
            ))}
          </div>
        )}

        {/* PER-CLASS METRICS */}
        {tab === 'models' && (
          <div>
            <h2 style={{ fontSize: 17, fontWeight: 600, marginBottom: 18, color: '#cbd5e1' }}>SciBERT NER — Per Entity Class (SciERC test set)</h2>
            {nerMetrics?.per_class_report ? (
              <div style={{ background: 'rgba(255,255,255,.04)', borderRadius: 16, padding: 20, marginBottom: 24, border: '1px solid rgba(99,102,241,.25)' }}>
                <div style={{ display: 'grid', gridTemplateColumns: '160px repeat(5,1fr)', fontSize: 13, gap: 2 }}>
                  {['Entity','Precision','Recall','F1','Support','Bar'].map(h => (
                    <div key={h} style={{ color: '#64748b', fontWeight: 600, padding: '8px 10px', borderBottom: '1px solid rgba(255,255,255,.07)' }}>{h}</div>
                  ))}
                  {Object.entries(nerMetrics.per_class_report)
                    .filter(([k]) => !k.includes('avg') && k !== 'accuracy')
                    .map(([ent, vals]: any) => [
                      <div key={`n-${ent}`} style={{ padding: '9px 10px', fontWeight: 600 }}>{ent}</div>,
                      <div key={`p-${ent}`} style={{ padding: '9px 10px', color: '#94a3b8' }}>{(vals.precision*100).toFixed(1)}%</div>,
                      <div key={`r-${ent}`} style={{ padding: '9px 10px', color: '#94a3b8' }}>{(vals.recall*100).toFixed(1)}%</div>,
                      <div key={`f-${ent}`} style={{ padding: '9px 10px', color: '#6366f1', fontWeight: 700 }}>{(vals['f1-score']*100).toFixed(1)}%</div>,
                      <div key={`s-${ent}`} style={{ padding: '9px 10px', color: '#64748b' }}>{vals.support}</div>,
                      <div key={`b-${ent}`} style={{ padding: '9px 10px', alignItems: 'center', display: 'flex' }}>
                        <div style={{ width: `${vals['f1-score']*100}%`, height: 6, background: 'linear-gradient(90deg,#6366f1,#8b5cf6)', borderRadius: 3 }} />
                      </div>,
                    ])}
                </div>
              </div>
            ) : <div style={{ color: '#64748b' }}>Start backend to load live metrics</div>}

            <h2 style={{ fontSize: 17, fontWeight: 600, marginBottom: 18, color: '#cbd5e1', marginTop: 28 }}>XGBoost Novelty — All Metrics</h2>
            {xgbMetrics && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5,1fr)', gap: 12 }}>
                {['test_accuracy','test_precision','test_recall','test_f1','test_roc_auc'].map(k => (
                  <div key={k} style={{ background: 'rgba(245,158,11,.08)', border: '1px solid rgba(245,158,11,.25)', borderRadius: 14, padding: '18px 14px', textAlign: 'center' }}>
                    <div style={{ fontSize: 26, fontWeight: 700, color: '#f59e0b' }}>{(xgbMetrics[k]*100).toFixed(1)}%</div>
                    <div style={{ fontSize: 11, color: '#64748b', marginTop: 5 }}>{k.replace('test_','').toUpperCase()}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* REAL KG TAB */}
        {tab === 'realkg' && (
          <div>
            <h2 style={{ fontSize: 17, fontWeight: 600, marginBottom: 6, color: '#cbd5e1' }}>🌐 Real KG — GraphSAGE on SciERC 500 Papers</h2>
            <p style={{ color: '#64748b', fontSize: 14, marginBottom: 24 }}>
              Graph built from 8,094 gold-annotated + SciBERT-predicted entities across 500 real NLP papers.
              Node features: sentence-transformers/all-MiniLM-L6-v2 → PCA-64.
            </p>

            {gsRealMetrics ? (
              <div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: 14, marginBottom: 24 }}>
                  {[
                    { label: 'ROC-AUC',  value: gsRealMetrics.test_roc_auc,  color: '#06b6d4' },
                    { label: 'F1 Score', value: gsRealMetrics.test_f1,        color: '#06b6d4' },
                    { label: 'Precision',value: gsRealMetrics.test_precision, color: '#6366f1' },
                    { label: 'Recall',   value: gsRealMetrics.test_recall,    color: '#6366f1' },
                  ].map(s => (
                    <div key={s.label} style={{ background: 'rgba(6,182,212,.08)', border: '1px solid rgba(6,182,212,.25)', borderRadius: 14, padding: '18px 14px', textAlign: 'center' }}>
                      <div style={{ fontSize: 26, fontWeight: 700, color: s.color }}>{typeof s.value === 'number' ? s.value.toFixed(4) : '…'}</div>
                      <div style={{ fontSize: 12, color: '#64748b', marginTop: 5 }}>{s.label}</div>
                    </div>
                  ))}
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 14 }}>
                  {[
                    { label: 'Real Nodes',   value: gsRealMetrics.n_nodes?.toLocaleString() },
                    { label: 'Real Edges',   value: gsRealMetrics.n_edges?.toLocaleString() },
                    { label: 'Feature Dim',  value: `${gsRealMetrics.node_feature_dim}-dim` },
                    { label: 'Papers Used',  value: gsRealMetrics.papers_used ?? 500 },
                    { label: 'Best Epoch',   value: gsRealMetrics.best_epoch },
                    { label: 'Train Time',   value: `${gsRealMetrics.training_time_min?.toFixed(1)} min` },
                  ].map(s => (
                    <div key={s.label} style={{ background: 'rgba(255,255,255,.04)', borderRadius: 12, padding: '14px 16px', border: '1px solid rgba(255,255,255,.08)' }}>
                      <div style={{ fontSize: 20, fontWeight: 700, color: '#e2e8f0' }}>{s.value ?? '…'}</div>
                      <div style={{ fontSize: 12, color: '#64748b', marginTop: 4 }}>{s.label}</div>
                    </div>
                  ))}
                </div>
                <div style={{ marginTop: 18, background: 'rgba(6,182,212,.08)', border: '1px solid rgba(6,182,212,.25)', borderRadius: 12, padding: '14px 18px', fontSize: 13 }}>
                  <strong style={{ color: '#06b6d4' }}>Graph Source:</strong>
                  <span style={{ color: '#94a3b8', marginLeft: 8 }}>{gsRealMetrics.graph_source}</span>
                </div>
              </div>
            ) : (
              <div style={{ background: 'rgba(6,182,212,.06)', border: '1px solid rgba(6,182,212,.2)', borderRadius: 16, padding: 32, textAlign: 'center' }}>
                <div style={{ fontSize: 40, marginBottom: 12 }}>🔄</div>
                <div style={{ color: '#06b6d4', fontWeight: 600, fontSize: 16, marginBottom: 8 }}>Real KG Training In Progress</div>
                <div style={{ color: '#64748b', fontSize: 14, marginBottom: 20 }}>
                  Building KG from 500 SciERC papers → extracting features → training GraphSAGE
                </div>
                <code style={{ background: 'rgba(0,0,0,.3)', color: '#94a3b8', padding: '10px 18px', borderRadius: 8, fontSize: 12, display: 'block' }}>
                  python ml/build_real_kg.py &amp;&amp; python ml/gap_detection/train_graphsage_real.py
                </code>
              </div>
            )}
          </div>
        )}

        {/* COMPARISON */}
        {tab === 'compare' && (
          <div>
            <h2 style={{ fontSize: 17, fontWeight: 600, marginBottom: 20, color: '#cbd5e1' }}>Baseline vs All Proposed Models</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {COMPARISON.map(c => (
                <div key={c.component} style={{ background: 'rgba(255,255,255,.04)', border: `1px solid ${c.color}28`, borderRadius: 14, padding: '18px 22px', display: 'grid', gridTemplateColumns: '200px 1fr 1fr 130px', alignItems: 'center', gap: 14 }}>
                  <div style={{ fontWeight: 700, color: '#e2e8f0', fontSize: 14 }}>{c.component}</div>
                  <div style={{ background: 'rgba(239,68,68,.07)', borderRadius: 10, padding: '10px 12px', border: '1px solid rgba(239,68,68,.18)' }}>
                    <div style={{ fontSize: 10, color: '#ef4444', fontWeight: 600, marginBottom: 3 }}>BASELINE</div>
                    <div style={{ color: '#94a3b8', fontSize: 12 }}>{c.baseline}</div>
                  </div>
                  <div style={{ background: `${c.color}10`, borderRadius: 10, padding: '10px 12px', border: `1px solid ${c.color}28` }}>
                    <div style={{ fontSize: 10, color: c.color, fontWeight: 600, marginBottom: 3 }}>PROPOSED</div>
                    <div style={{ color: '#e2e8f0', fontSize: 12, fontWeight: 600 }}>{c.proposed}</div>
                    <div style={{ color: c.color, fontSize: 14, fontWeight: 700, marginTop: 4 }}>{c.metric}</div>
                  </div>
                  <div style={{ textAlign: 'center' }}>
                    <div style={{ fontSize: 20, fontWeight: 700, color: c.delta === 'TBD' ? '#64748b' : '#10b981' }}>{c.delta}</div>
                    <div style={{ fontSize: 11, color: '#475569' }}>improvement</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* LIVE INFERENCE */}
        {tab === 'live' && (
          <div>
            <h2 style={{ fontSize: 17, fontWeight: 600, marginBottom: 6, color: '#cbd5e1' }}>⚡ Live SciBERT NER (F1=0.60)</h2>
            <p style={{ color: '#64748b', fontSize: 13, marginBottom: 20 }}>Runs the fine-tuned checkpoint-585 model on any scientific text in real time.</p>
            <div style={{ background: 'rgba(255,255,255,.04)', border: '1px solid rgba(255,255,255,.09)', borderRadius: 16, padding: 22 }}>
              <textarea value={liveText} onChange={e => setLiveText(e.target.value)} rows={4}
                style={{ width: '100%', background: 'rgba(255,255,255,.05)', border: '1px solid rgba(255,255,255,.1)', borderRadius: 10, padding: '12px 14px', color: '#e2e8f0', fontSize: 14, resize: 'vertical', outline: 'none', boxSizing: 'border-box', fontFamily: 'inherit' }} />
              <button onClick={runNER} disabled={liveLoading || !liveText.trim()}
                style={{ marginTop: 12, background: liveLoading ? 'rgba(99,102,241,.4)' : 'linear-gradient(135deg,#6366f1,#8b5cf6)', border: 'none', borderRadius: 10, padding: '11px 26px', color: '#fff', fontWeight: 700, fontSize: 14, cursor: liveLoading ? 'not-allowed' : 'pointer' }}>
                {liveLoading ? '🔄 Running SciBERT…' : '▶ Extract Entities'}
              </button>
              {liveResult && !liveResult.error && (
                <div style={{ marginTop: 20 }}>
                  <div style={{ fontSize: 12, color: '#64748b', marginBottom: 10 }}>
                    Found <strong style={{ color: '#6366f1' }}>{liveResult.entities?.length}</strong> entities ·
                    Model: <code style={{ color: '#8b5cf6' }}>{liveResult.model}</code> ·
                    Trained: <strong style={{ color: liveResult.using_trained_model ? '#10b981' : '#f59e0b' }}>{String(liveResult.using_trained_model)}</strong>
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    {(liveResult.entities || []).map((e: any, i: number) => {
                      const cs: Record<string,string> = { METHOD:'#6366f1', DATASET:'#10b981', METRIC:'#f59e0b', DOMAIN:'#ec4899', CONCEPT:'#64748b', LIMITATION:'#ef4444', TASK:'#8b5cf6' };
                      const c = cs[e.entity] || '#6366f1';
                      return (
                        <div key={i} style={{ background: `${c}15`, border: `1px solid ${c}35`, borderRadius: 8, padding: '5px 11px' }}>
                          <span style={{ color: c, fontWeight: 700, fontSize: 10 }}>{e.entity}</span>
                          <span style={{ color: '#e2e8f0', marginLeft: 7, fontSize: 13 }}>{e.word}</span>
                          <span style={{ color: '#475569', marginLeft: 5, fontSize: 11 }}>({(e.score * 100).toFixed(0)}%)</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
              {liveResult?.error && <div style={{ marginTop: 14, color: '#ef4444', fontSize: 13 }}>Error: {liveResult.error}</div>}
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
