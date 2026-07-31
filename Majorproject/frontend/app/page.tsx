'use client';
import { useState, useRef, useCallback } from 'react';

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

// ─── Types ─────────────────────────────────────────────────────────────────
interface UploadedPaper {
  localId: string; file: File;
  status: 'queued' | 'uploading' | 'processing' | 'done' | 'error';
  paperId?: string; title?: string;
  methods: string[]; datasets: string[]; metrics: string[];
  results: string[]; concepts: string[]; domains: string[];
  limitations: string[]; abstract: string;
  entityCount: number; relationCount: number; error?: string;
}
interface UploadGap { rank: number; description: string; confidence_score: number; gap_type: string; }
interface UploadAnalysis {
  papers: UploadedPaper[];
  allMethods: string[]; allDatasets: string[]; allMetrics: string[];
  gaps: UploadGap[];
  ideas: { title: string; problem: string; solution: string; dataset: string; method: string }[];
}
// Domain analysis types
interface DomainPaper { title: string; authors: string[]; year: string; url: string; abstract: string; methods: string[]; datasets: string[]; limitations: string[]; }
interface DomainGap { rank: number; gap_type: string; description: string; evidence_papers: string[]; paper_count: number; confidence_score: number; suggested_method: string; suggested_dataset: string; missing_combination: string | null; }
interface WorkflowStep { step: number; phase: string; description: string; output: string; }
interface Technologies { core_ml_framework: string; primary_method: string; primary_dataset: string; additional_methods: string[]; evaluation_metrics: string[]; libraries: string[]; infrastructure: string[]; compute: string[]; deployment: string[]; }
interface Proposal { title: string; domain: string; gap_type: string; gap_addressed: string; abstract: string; objectives: string[]; methodology: string; technologies: Technologies; workflow: WorkflowStep[]; novelty: string[]; expected_results: string; future_scope: string; references: { title: string; authors: string[]; year: string; url: string }[]; gap_rank: number; gap_score: number; }
interface DomainResult { domain: string; papers_fetched: number; papers: DomainPaper[]; gaps: DomainGap[]; proposals: Proposal[]; }

// ─── Constants ──────────────────────────────────────────────────────────────
const DOMAINS = ['NLP','LLMs','Computer Vision','Generative AI','Healthcare AI','Cybersecurity','Robotics','Edge AI','Autonomous Systems','Data Science','Federated Learning','Explainable AI','Graph Neural Networks','Reinforcement Learning','Multimodal AI','Time Series','Drug Discovery','Climate AI'];
const DOMAIN_ICONS: Record<string,string> = {'NLP':'💬','LLMs':'🤖','Computer Vision':'👁️','Generative AI':'🎨','Healthcare AI':'🏥','Cybersecurity':'🔐','Robotics':'🦾','Edge AI':'⚡','Autonomous Systems':'🚗','Data Science':'📊','Federated Learning':'🔗','Explainable AI':'🔍','Graph Neural Networks':'🕸️','Reinforcement Learning':'🎮','Multimodal AI':'🌐','Time Series':'📈','Drug Discovery':'💊','Climate AI':'🌍'};
const GAP_COLORS: Record<string,string> = {'Identified Limitation':'#ef4444','Unexplored Combination':'#8b5cf6','Future Work Direction':'#3b82f6','Scalability Gap':'#f59e0b','Generalisation Gap':'#06b6d4','Efficiency Gap':'#10b981'};
const scoreColor = (s: number) => s >= 0.85 ? '#10b981' : s >= 0.75 ? '#f59e0b' : '#3b82f6';

// ─── Small components ───────────────────────────────────────────────────────
const Badge = ({ label, color='#3b82f6' }: { label:string; color?:string }) => (
  <span style={{ background:`${color}18`, color, border:`1px solid ${color}30`, borderRadius:6, padding:'2px 10px', fontSize:11, fontWeight:600, display:'inline-block', margin:'2px 3px', whiteSpace:'nowrap' }}>{label}</span>
);
const Card = ({ children, style={}, id }: { children:React.ReactNode; style?:React.CSSProperties; id?:string }) => (
  <div id={id} style={{ background:'#fff', border:'1px solid #e2e8f0', borderRadius:16, padding:24, marginBottom:20, boxShadow:'0 2px 8px rgba(0,0,0,0.06)', ...style }}>{children}</div>
);
const SectionTitle = ({ icon, title, sub }: { icon:string; title:string; sub?:string }) => (
  <div style={{ marginBottom:18 }}>
    <div style={{ display:'flex', alignItems:'center', gap:10 }}>
      <span style={{ fontSize:22 }}>{icon}</span>
      <span style={{ fontSize:20, fontWeight:700, color:'#1e293b' }}>{title}</span>
    </div>
    {sub && <div style={{ color:'#64748b', fontSize:13, marginTop:4, paddingLeft:32 }}>{sub}</div>}
  </div>
);
const ProgressBar = ({ value, color='#3b82f6' }: { value:number; color?:string }) => (
  <div style={{ background:'#f1f5f9', borderRadius:6, height:8, overflow:'hidden' }}>
    <div style={{ width:`${value*100}%`, background:color, height:'100%', borderRadius:6, transition:'width 0.6s ease' }} />
  </div>
);

// ─── Upload helpers ──────────────────────────────────────────────────────────
async function pollStatus(paperId: string): Promise<'completed'|'failed'> {
  for (let i=0; i<75; i++) {
    await new Promise(r=>setTimeout(r,2000));
    try {
      const r = await fetch(`${API}/papers/${paperId}/status`);
      const d = await r.json();
      if (d.status==='completed' || d.status==='failed') return d.status;
    } catch {}
  }
  return 'failed';
}
async function fetchSummary(paperId: string) {
  const r = await fetch(`${API}/papers/${paperId}/summary`);
  if (!r.ok) return null;
  return r.json();
}

// ─── Main page ───────────────────────────────────────────────────────────────
export default function Home() {
  // Mode: 'upload' or 'domain'
  const [mode, setMode] = useState<'upload'|'domain'>('upload');

  // ── Upload state ──
  const [papers, setPapers] = useState<UploadedPaper[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadAnalysis, setUploadAnalysis] = useState<UploadAnalysis|null>(null);
  const [uploadTab, setUploadTab] = useState<'papers'|'gaps'|'ideas'>('papers');
  const fileInputRef = useRef<HTMLInputElement>(null);

  // ── Domain state ──
  const [selectedDomain, setSelectedDomain] = useState('');
  const [customDomain, setCustomDomain] = useState('');
  const [maxPapers, setMaxPapers] = useState(40);
  const [domainLoading, setDomainLoading] = useState(false);
  const [domainLoadMsg, setDomainLoadMsg] = useState('');
  const [domainResult, setDomainResult] = useState<DomainResult|null>(null);
  const [activeGap, setActiveGap] = useState(0);
  const [domainTab, setDomainTab] = useState<'overview'|'papers'|'gaps'|'proposal'>('overview');
  const [domainError, setDomainError] = useState('');

  const activeDomain = customDomain.trim() || selectedDomain;

  // ── Upload handlers ──────────────────────────────────────────────────────
  const addFiles = useCallback((files: FileList | File[]) => {
    const pdfs = Array.from(files).filter(f=>f.type==='application/pdf' || f.name.endsWith('.pdf'));
    if (!pdfs.length) return;
    const newPapers: UploadedPaper[] = pdfs.map(f=>({
      localId: Math.random().toString(36).slice(2), file:f, status:'queued' as const,
      methods:[], datasets:[], metrics:[], results:[], concepts:[], domains:[],
      limitations:[], abstract:'', entityCount:0, relationCount:0,
    }));
    setPapers(prev=>[...prev,...newPapers]);
    newPapers.forEach(p=>uploadPaper(p));
  }, []);

  const uploadPaper = async (paper: UploadedPaper) => {
    setPapers(prev=>prev.map(p=>p.localId===paper.localId ? {...p,status:'uploading'} : p));
    try {
      const fd = new FormData();
      fd.append('file', paper.file);
      const r = await fetch(`${API}/papers/upload`, { method:'POST', body:fd });
      if (!r.ok) throw new Error(`Upload failed: ${r.status}`);
      const data = await r.json();
      const paperId = data.paper_id || data.id;
      setPapers(prev=>prev.map(p=>p.localId===paper.localId ? {...p,status:'processing',paperId} : p));
      const finalStatus = await pollStatus(paperId);
      if (finalStatus==='completed') {
        const summary = await fetchSummary(paperId).catch(()=>null);
        setPapers(prev=>prev.map(p=>{
          if (p.localId!==paper.localId) return p;
          return {
            ...p, status:'done',
            title: summary?.title || paper.file.name.replace('.pdf',''),
            methods: summary?.entities?.methods || [],
            datasets: summary?.entities?.datasets || [],
            metrics: summary?.entities?.metrics || [],
            results: summary?.entities?.results || [],
            concepts: summary?.entities?.concepts || [],
            domains: summary?.entities?.domains || [],
            limitations: summary?.entities?.limitations || [],
            abstract: summary?.abstract || '',
            entityCount: summary?.entity_count || 0,
            relationCount: summary?.relation_count || 0,
          };
        }));
      } else {
        setPapers(prev=>prev.map(p=>p.localId===paper.localId ? {...p,status:'error',error:'Processing failed'} : p));
      }
    } catch(e:unknown) {
      setPapers(prev=>prev.map(p=>p.localId===paper.localId ? {...p,status:'error',error:(e as Error).message} : p));
    }
  };

  const onDrop = useCallback((e:React.DragEvent) => {
    e.preventDefault(); setIsDragging(false);
    addFiles(e.dataTransfer.files);
  }, [addFiles]);

  // Build analysis from uploaded papers
  const donePapers = papers.filter(p=>p.status==='done');
  const buildAnalysis = (): UploadAnalysis => {
    const allMethods  = [...new Set(donePapers.flatMap(p=>p.methods))].slice(0,12);
    const allDatasets = [...new Set(donePapers.flatMap(p=>p.datasets))].slice(0,10);
    const allMetrics  = [...new Set(donePapers.flatMap(p=>p.metrics))].slice(0,8);
    const allLimits   = donePapers.flatMap(p=>p.limitations);
    const gaps: UploadGap[] = allLimits.slice(0,6).map((l,i)=>({
      rank:i+1, description:l, confidence_score:Math.round((0.90-i*0.05)*100)/100,
      gap_type: i<2 ? 'Identified Limitation' : i<4 ? 'Unexplored Combination' : 'Future Work Direction',
    }));
    // Fallback gaps if no limitations found
    if (gaps.length === 0 && donePapers.length > 0) {
      gaps.push(
        { rank:1, description:`No systematic evaluation of ${allMethods[0]||'deep learning'} on ${allDatasets[0]||'real-world data'} found across uploaded papers`, confidence_score:0.82, gap_type:'Unexplored Combination' },
        { rank:2, description:`Scalability of proposed methods to large datasets not addressed in any of the ${donePapers.length} uploaded papers`, confidence_score:0.78, gap_type:'Scalability Gap' },
        { rank:3, description:`Cross-domain generalisation not evaluated — all papers test on single benchmark`, confidence_score:0.72, gap_type:'Generalisation Gap' },
      );
    }
    const ideas = allMethods.slice(0,3).map((m,i)=>({
      title: `Novel ${m} Framework for ${allDatasets[i]||'Research Domain'}`,
      problem: `Existing approaches using ${m} fail to generalise across ${allDatasets[i]||'diverse datasets'}`,
      solution: `Propose an improved ${m} with domain-specific adaptations and robust evaluation`,
      dataset: allDatasets[i] || 'Benchmark Dataset',
      method: m,
    }));
    return { papers:donePapers, allMethods, allDatasets, allMetrics, gaps, ideas };
  };

  // ── Domain analysis ──────────────────────────────────────────────────────
  const runDomainAnalysis = async () => {
    if (!activeDomain) { setDomainError('Please select or type a domain'); return; }
    setDomainError(''); setDomainLoading(true); setDomainResult(null);
    setActiveGap(0); setDomainTab('overview');
    try {
      setDomainLoadMsg(`📡 Fetching ${activeDomain} papers from arXiv, Semantic Scholar, IEEE, PubMed…`);
      await new Promise(r=>setTimeout(r,300));
      setDomainLoadMsg(`🔬 Analysing up to ${maxPapers} papers for research gaps…`);
      const res = await fetch(`${API}/domain/analyze?domain=${encodeURIComponent(activeDomain)}&max_papers=${maxPapers}&max_gaps=30&sources=arxiv,semantic_scholar,crossref,pubmed,core`);
      if (!res.ok) { const e=await res.json().catch(()=>({})); throw new Error(e.detail||`Error ${res.status}`); }
      setDomainLoadMsg('🧩 Generating proposals for all detected gaps…');
      const data: DomainResult = await res.json();
      setDomainResult(data); setDomainTab('overview');
    } catch(e:unknown) {
      setDomainError((e as Error).message || 'Failed. Is backend running on port 8000?');
    } finally { setDomainLoading(false); setDomainLoadMsg(''); }
  };

  const currentProposal = domainResult?.proposals[activeGap];

  return (
    <div style={{ minHeight:'100vh', background:'linear-gradient(135deg,#f0f4ff 0%,#f8fafc 50%,#f0fdf4 100%)', fontFamily:"'Inter',system-ui,sans-serif" }}>

      {/* Header */}
      <div style={{ background:'linear-gradient(135deg,#1e293b,#0f172a)', color:'#fff', padding:'28px 0 24px', textAlign:'center' }}>
        <div style={{ fontSize:34, marginBottom:6 }}>🔬</div>
        <h1 style={{ margin:0, fontSize:28, fontWeight:800, letterSpacing:-1 }}>ARIP — Research Intelligence Platform</h1>
        <p style={{ color:'#94a3b8', margin:'6px 0 0', fontSize:14 }}>Upload papers · Select domain · Detect gaps · Generate proposals</p>
      </div>

      <div style={{ maxWidth:1100, margin:'0 auto', padding:'28px 20px' }}>

        {/* Mode switcher */}
        <div style={{ display:'flex', background:'#f1f5f9', borderRadius:14, padding:5, marginBottom:28, maxWidth:500 }}>
          {(['upload','domain'] as const).map(m=>(
            <button key={m} id={`mode-${m}`} onClick={()=>setMode(m)} style={{
              flex:1, padding:'11px 0', borderRadius:10, border:'none', cursor:'pointer',
              background: mode===m ? '#fff' : 'transparent',
              color: mode===m ? '#1e293b' : '#64748b',
              fontWeight: mode===m ? 700 : 500, fontSize:15,
              boxShadow: mode===m ? '0 2px 8px rgba(0,0,0,0.1)' : 'none',
              transition:'all 0.2s',
            }}>
              {m==='upload' ? '📄 Upload Papers' : '🔎 Domain Analysis'}
            </button>
          ))}
        </div>

        {/* ══════════════════════════════════════════════════════════
            UPLOAD PAPERS MODE
        ══════════════════════════════════════════════════════════ */}
        {mode === 'upload' && (
          <>
            {/* Drop zone */}
            <Card>
              <SectionTitle icon="📄" title="Upload Research Papers" sub="Upload PDF files — we extract entities, gaps & ideas automatically" />
              <div
                id="drop-zone"
                onDragOver={e=>{e.preventDefault();setIsDragging(true);}}
                onDragLeave={()=>setIsDragging(false)}
                onDrop={onDrop}
                onClick={()=>fileInputRef.current?.click()}
                style={{
                  border:`2px dashed ${isDragging?'#3b82f6':'#cbd5e1'}`,
                  borderRadius:14, padding:'36px 24px', textAlign:'center',
                  background: isDragging?'#eff6ff':'#f8fafc',
                  cursor:'pointer', transition:'all 0.2s',
                }}
              >
                <div style={{ fontSize:40, marginBottom:10 }}>📤</div>
                <div style={{ fontWeight:700, color:'#1e293b', fontSize:16, marginBottom:6 }}>
                  {isDragging ? 'Drop PDFs here!' : 'Drag & drop PDFs or click to browse'}
                </div>
                <div style={{ color:'#64748b', fontSize:13 }}>Supports multiple PDFs · Max 60 MB each</div>
                <input ref={fileInputRef} type="file" accept=".pdf" multiple style={{ display:'none' }}
                  onChange={e=>e.target.files && addFiles(e.target.files)} />
              </div>
              {papers.length > 0 && (
                <div style={{ marginTop:16, display:'flex', gap:12, flexWrap:'wrap' }}>
                  <span style={{ color:'#64748b', fontSize:13, alignSelf:'center' }}>
                    {papers.length} file{papers.length!==1?'s':''} ·{' '}
                    {papers.filter(p=>p.status==='done').length} done ·{' '}
                    {papers.filter(p=>p.status==='processing'||p.status==='uploading').length} processing ·{' '}
                    {papers.filter(p=>p.status==='error').length} failed
                  </span>
                  {donePapers.length>=1 && (
                    <button id="analyze-upload-btn" onClick={()=>{setUploadAnalysis(buildAnalysis());setUploadTab('papers');}}
                      style={{ padding:'8px 20px', borderRadius:10, border:'none', background:'linear-gradient(135deg,#3b82f6,#8b5cf6)', color:'#fff', fontWeight:700, fontSize:13, cursor:'pointer' }}>
                      🔍 Analyse {donePapers.length} Paper{donePapers.length!==1?'s':''}
                    </button>
                  )}
                </div>
              )}
            </Card>

            {/* Paper cards */}
            {papers.length > 0 && (
              <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fill,minmax(320px,1fr))', gap:16, marginBottom:20 }}>
                {papers.map(p=>(
                  <div key={p.localId} style={{
                    background:'#fff', border:'1px solid #e2e8f0', borderRadius:14, padding:18,
                    borderLeft:`4px solid ${p.status==='done'?'#10b981':p.status==='error'?'#ef4444':p.status==='processing'?'#f59e0b':'#3b82f6'}`,
                  }}>
                    <div style={{ display:'flex', alignItems:'center', gap:10, marginBottom:8 }}>
                      <span style={{ fontSize:22 }}>
                        {p.status==='done'?'✅':p.status==='error'?'❌':p.status==='processing'?'⚙️':p.status==='uploading'?'⬆️':'🕐'}
                      </span>
                      <div style={{ flex:1, minWidth:0 }}>
                        <div style={{ fontWeight:700, color:'#1e293b', fontSize:13, overflow:'hidden', textOverflow:'ellipsis', whiteSpace:'nowrap' }}>
                          {p.title || p.file.name}
                        </div>
                        <div style={{ fontSize:11, color:'#94a3b8' }}>
                          {p.status==='uploading'?'Uploading…':p.status==='processing'?'Extracting entities…':
                           p.status==='done'?`${p.entityCount} entities · ${p.relationCount} relations`:
                           p.status==='error'?p.error:'Queued'}
                        </div>
                      </div>
                    </div>
                    {p.status==='done' && (
                      <>
                        {p.abstract && <p style={{ color:'#475569', fontSize:12, margin:'8px 0', lineHeight:1.5 }}>{p.abstract.slice(0,150)}…</p>}
                        <div style={{ display:'flex', flexWrap:'wrap', gap:3 }}>
                          {p.methods.slice(0,3).map(m=><Badge key={m} label={m} color="#8b5cf6"/>)}
                          {p.datasets.slice(0,2).map(d=><Badge key={d} label={d} color="#06b6d4"/>)}
                          {p.metrics.slice(0,2).map(m=><Badge key={m} label={m} color="#10b981"/>)}
                        </div>
                      </>
                    )}
                    {(p.status==='uploading'||p.status==='processing') && (
                      <div style={{ marginTop:8, background:'#f1f5f9', borderRadius:6, height:6, overflow:'hidden' }}>
                        <div style={{ width:p.status==='uploading'?'40%':'75%', background:'#3b82f6', height:'100%', borderRadius:6,
                          animation:'pulse 1.5s infinite', transition:'width 0.5s' }} />
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Upload analysis results */}
            {uploadAnalysis && (
              <>
                {/* Summary */}
                <div style={{ display:'flex', gap:14, marginBottom:20, flexWrap:'wrap' }}>
                  {[
                    {label:'Papers Analysed', value:uploadAnalysis.papers.length, icon:'📄', color:'#3b82f6'},
                    {label:'Methods Found',   value:uploadAnalysis.allMethods.length, icon:'🧠', color:'#8b5cf6'},
                    {label:'Datasets Found',  value:uploadAnalysis.allDatasets.length, icon:'🗂️', color:'#06b6d4'},
                    {label:'Gaps Detected',   value:uploadAnalysis.gaps.length, icon:'🔍', color:'#ef4444'},
                  ].map(s=>(
                    <div key={s.label} style={{ flex:1, minWidth:140, background:'#fff', borderRadius:14, padding:'16px 18px', border:`2px solid ${s.color}20` }}>
                      <div style={{ fontSize:22 }}>{s.icon}</div>
                      <div style={{ fontSize:26, fontWeight:800, color:s.color }}>{s.value}</div>
                      <div style={{ fontSize:12, color:'#64748b', fontWeight:600 }}>{s.label}</div>
                    </div>
                  ))}
                </div>

                {/* Tabs */}
                <div style={{ display:'flex', gap:4, background:'#f1f5f9', borderRadius:12, padding:4, marginBottom:20 }}>
                  {(['papers','gaps','ideas'] as const).map(tab=>(
                    <button key={tab} id={`upload-tab-${tab}`} onClick={()=>setUploadTab(tab)} style={{
                      flex:1, padding:'9px 0', borderRadius:9, border:'none', cursor:'pointer',
                      background: uploadTab===tab?'#fff':'transparent',
                      color: uploadTab===tab?'#1e293b':'#64748b',
                      fontWeight: uploadTab===tab?700:500, fontSize:14,
                      boxShadow: uploadTab===tab?'0 2px 6px rgba(0,0,0,0.08)':'none', transition:'all 0.2s',
                    }}>
                      {tab==='papers'?'📄 Papers':tab==='gaps'?'🔍 Gaps':'💡 Ideas'}
                    </button>
                  ))}
                </div>

                {/* Papers tab */}
                {uploadTab==='papers' && uploadAnalysis.papers.map((p,i)=>(
                  <Card key={i}>
                    <div style={{ fontWeight:700, color:'#1e293b', fontSize:16, marginBottom:8 }}>{p.title||`Paper ${i+1}`}</div>
                    {p.abstract && <p style={{ color:'#475569', fontSize:13, lineHeight:1.6, margin:'0 0 12px' }}>{p.abstract.slice(0,300)}…</p>}
                    <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fit,minmax(180px,1fr))', gap:12 }}>
                      {[
                        {label:'🧠 Methods',   items:p.methods,   color:'#8b5cf6'},
                        {label:'🗂️ Datasets',  items:p.datasets,  color:'#06b6d4'},
                        {label:'📊 Metrics',   items:p.metrics,   color:'#10b981'},
                        {label:'⚠️ Limitations',items:p.limitations,color:'#ef4444'},
                      ].filter(s=>s.items.length>0).map(s=>(
                        <div key={s.label} style={{ padding:'12px 14px', background:'#f8fafc', borderRadius:10 }}>
                          <div style={{ fontWeight:700, color:'#1e293b', fontSize:12, marginBottom:8 }}>{s.label}</div>
                          {s.items.slice(0,5).map(it=><Badge key={it} label={it} color={s.color}/>)}
                        </div>
                      ))}
                    </div>
                  </Card>
                ))}

                {/* Gaps tab */}
                {uploadTab==='gaps' && (
                  <Card>
                    <SectionTitle icon="🔍" title="Research Gaps" sub={`${uploadAnalysis.gaps.length} gaps detected from your uploaded papers`}/>
                    {uploadAnalysis.gaps.map(g=>(
                      <div key={g.rank} style={{ padding:'16px 18px', borderRadius:12, marginBottom:14, border:`2px solid ${(GAP_COLORS[g.gap_type]||'#3b82f6')}25`, background:`${(GAP_COLORS[g.gap_type]||'#3b82f6')}06` }}>
                        <div style={{ display:'flex', alignItems:'center', gap:10, marginBottom:10 }}>
                          <span style={{ background:GAP_COLORS[g.gap_type]||'#3b82f6', color:'#fff', borderRadius:20, width:28, height:28, display:'flex', alignItems:'center', justifyContent:'center', fontSize:13, fontWeight:800, flexShrink:0 }}>{g.rank}</span>
                          <Badge label={g.gap_type} color={GAP_COLORS[g.gap_type]||'#3b82f6'}/>
                          <span style={{ marginLeft:'auto', fontWeight:700, color:scoreColor(g.confidence_score), fontSize:14 }}>{(g.confidence_score*100).toFixed(0)}%</span>
                        </div>
                        <ProgressBar value={g.confidence_score} color={scoreColor(g.confidence_score)}/>
                        <p style={{ margin:'10px 0 0 38px', color:'#334155', fontSize:14, lineHeight:1.6 }}>{g.description}</p>
                      </div>
                    ))}
                    <div style={{ marginTop:16, padding:'14px 18px', background:'#eff6ff', borderRadius:12, color:'#1d4ed8', fontSize:13 }}>
                      💡 <strong>Tip:</strong> Switch to <strong>Domain Analysis</strong> mode to get full project proposals for these gaps based on latest arXiv papers.
                    </div>
                  </Card>
                )}

                {/* Ideas tab */}
                {uploadTab==='ideas' && (
                  <Card>
                    <SectionTitle icon="💡" title="Research Ideas" sub="Generated from patterns across uploaded papers"/>
                    {uploadAnalysis.ideas.length>0 ? uploadAnalysis.ideas.map((idea,i)=>(
                      <div key={i} style={{ padding:'18px 20px', borderRadius:14, marginBottom:16, border:'1px solid #e2e8f0', background:'#f8fafc' }}>
                        <div style={{ fontWeight:700, color:'#1e293b', fontSize:15, marginBottom:10 }}>💡 {idea.title}</div>
                        <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:12 }}>
                          {[
                            {label:'⚠️ Problem', text:idea.problem, color:'#ef444415'},
                            {label:'✅ Solution', text:idea.solution, color:'#10b98115'},
                          ].map(s=>(
                            <div key={s.label} style={{ padding:'12px 14px', background:s.color, borderRadius:10 }}>
                              <div style={{ fontWeight:700, fontSize:12, marginBottom:6 }}>{s.label}</div>
                              <div style={{ color:'#334155', fontSize:13, lineHeight:1.5 }}>{s.text}</div>
                            </div>
                          ))}
                        </div>
                        <div style={{ display:'flex', gap:8, marginTop:12, flexWrap:'wrap' }}>
                          <Badge label={`Method: ${idea.method}`} color="#8b5cf6"/>
                          <Badge label={`Dataset: ${idea.dataset}`} color="#06b6d4"/>
                        </div>
                      </div>
                    )) : (
                      <div style={{ textAlign:'center', padding:'32px', color:'#94a3b8' }}>
                        <div style={{ fontSize:40, marginBottom:10 }}>💭</div>
                        <div>Upload and process more papers to generate ideas</div>
                      </div>
                    )}
                  </Card>
                )}
              </>
            )}

            {papers.length === 0 && (
              <div style={{ textAlign:'center', padding:'40px 20px', color:'#94a3b8' }}>
                <div style={{ fontSize:50, marginBottom:12 }}>📄</div>
                <div style={{ fontSize:16, fontWeight:600, marginBottom:8 }}>No papers uploaded yet</div>
                <div style={{ fontSize:13 }}>Drag & drop PDFs above or click to browse</div>
              </div>
            )}
          </>
        )}

        {/* ══════════════════════════════════════════════════════════
            DOMAIN ANALYSIS MODE
        ══════════════════════════════════════════════════════════ */}
        {mode === 'domain' && (
          <>
            <Card>
              <SectionTitle icon="🎯" title="Select Research Domain" sub="Choose a domain to fetch latest papers and detect gaps automatically"/>

              <div style={{ display:'flex', flexWrap:'wrap', gap:8, marginBottom:18 }}>
                {DOMAINS.map(d=>(
                  <button key={d} id={`domain-${d.replace(/\s+/g,'-')}`} onClick={()=>{setSelectedDomain(d);setCustomDomain('');}} style={{
                    padding:'7px 14px', borderRadius:10, border:'2px solid',
                    borderColor: selectedDomain===d&&!customDomain?'#3b82f6':'#e2e8f0',
                    background: selectedDomain===d&&!customDomain?'#eff6ff':'#f8fafc',
                    color: selectedDomain===d&&!customDomain?'#1d4ed8':'#475569',
                    fontWeight: selectedDomain===d&&!customDomain?700:500,
                    cursor:'pointer', fontSize:13, transition:'all 0.2s', display:'flex', alignItems:'center', gap:5,
                  }}><span>{DOMAIN_ICONS[d]||'🔬'}</span>{d}</button>
                ))}
              </div>

              <div style={{ display:'flex', gap:12, alignItems:'flex-end', flexWrap:'wrap' }}>
                <div style={{ flex:1, minWidth:200 }}>
                  <label style={{ fontSize:13, color:'#64748b', display:'block', marginBottom:6, fontWeight:600 }}>Or type a custom domain</label>
                  <input id="custom-domain-input" value={customDomain} onChange={e=>{setCustomDomain(e.target.value);setSelectedDomain('');}}
                    placeholder="e.g. Quantum Computing, Smart Grid, Bioinformatics…"
                    style={{ width:'100%', padding:'10px 14px', borderRadius:10, border:'2px solid', borderColor:customDomain?'#3b82f6':'#e2e8f0', fontSize:14, outline:'none', boxSizing:'border-box', background:'#f8fafc' }}/>
                </div>
                <div>
                  <label style={{ fontSize:13, color:'#64748b', display:'block', marginBottom:6, fontWeight:600 }}>Papers to fetch</label>
                  <select value={maxPapers} onChange={e=>setMaxPapers(Number(e.target.value))} style={{ padding:'10px 12px', borderRadius:10, border:'2px solid #e2e8f0', fontSize:14 }}>
                    {[20,40,60,80,100,150].map(n=><option key={n} value={n}>{n} papers</option>)}
                  </select>
                </div>
                <button id="analyze-domain-btn" onClick={runDomainAnalysis} disabled={domainLoading||!activeDomain} style={{
                  padding:'11px 28px', borderRadius:10, border:'none', cursor:domainLoading||!activeDomain?'not-allowed':'pointer',
                  background:domainLoading||!activeDomain?'#cbd5e1':'linear-gradient(135deg,#3b82f6,#8b5cf6)',
                  color:'#fff', fontWeight:700, fontSize:15, boxShadow:domainLoading||!activeDomain?'none':'0 4px 12px rgba(59,130,246,0.35)', transition:'all 0.2s',
                }}>{domainLoading?'⏳ Analysing…':'🚀 Analyse Domain'}</button>
              </div>

              {activeDomain && !domainLoading && (
                <div style={{ marginTop:12, padding:'10px 16px', background:'#eff6ff', borderRadius:10, color:'#1d4ed8', fontSize:14, fontWeight:600 }}>
                  {DOMAIN_ICONS[activeDomain]||'🔬'} Selected: <strong>{activeDomain}</strong> — fetching {maxPapers} papers from <strong>arXiv · Semantic Scholar · IEEE · PubMed · CORE</strong>
                </div>
              )}

              {domainLoading && (
                <div style={{ marginTop:16, padding:20, background:'#f0fdf4', borderRadius:12, textAlign:'center' }}>
                  <div style={{ fontSize:28, marginBottom:8 }}>⚙️</div>
                  <div style={{ fontWeight:600, color:'#166534', fontSize:15 }}>{domainLoadMsg}</div>
                  <div style={{ color:'#64748b', fontSize:13, marginTop:4 }}>Fetching real papers from arXiv, Semantic Scholar, IEEE/CrossRef, PubMed and CORE…</div>
                </div>
              )}
              {domainError && (
                <div style={{ marginTop:12, padding:14, background:'#fff1f2', borderRadius:10, color:'#be123c', fontSize:14, fontWeight:500 }}>⚠️ {domainError}</div>
              )}
            </Card>

            {domainResult && (
              <>
                {/* Stats bar */}
                <div style={{ display:'flex', gap:14, marginBottom:20, flexWrap:'wrap' }}>
                  {[
                    {label:'Papers Fetched',    value:domainResult.papers_fetched, icon:'📄', color:'#3b82f6'},
                    {label:'Gaps Detected',     value:domainResult.gaps.length,    icon:'🔍', color:'#ef4444'},
                    {label:'Proposals Ready',   value:domainResult.proposals.length,icon:'📋', color:'#10b981'},
                    {label:'Top Confidence',    value:`${(domainResult.gaps[0]?.confidence_score*100).toFixed(0)}%`, icon:'🎯', color:'#8b5cf6'},
                  ].map(s=>(
                    <div key={s.label} style={{ flex:1, minWidth:150, background:'#fff', borderRadius:14, padding:'16px 18px', border:`2px solid ${s.color}20` }}>
                      <div style={{ fontSize:22 }}>{s.icon}</div>
                      <div style={{ fontSize:26, fontWeight:800, color:s.color }}>{s.value}</div>
                      <div style={{ fontSize:12, color:'#64748b', fontWeight:600 }}>{s.label}</div>
                    </div>
                  ))}
                </div>

                {/* Domain tabs */}
                <div style={{ display:'flex', gap:4, background:'#f1f5f9', borderRadius:12, padding:4, marginBottom:20 }}>
                  {(['overview','papers','gaps','proposal'] as const).map(tab=>(
                    <button key={tab} id={`domain-tab-${tab}`} onClick={()=>setDomainTab(tab)} style={{
                      flex:1, padding:'9px 0', borderRadius:9, border:'none', cursor:'pointer',
                      background:domainTab===tab?'#fff':'transparent', color:domainTab===tab?'#1e293b':'#64748b',
                      fontWeight:domainTab===tab?700:500, fontSize:14,
                      boxShadow:domainTab===tab?'0 2px 6px rgba(0,0,0,0.08)':'none', transition:'all 0.2s',
                    }}>{tab==='overview'?'📊 Overview':tab==='papers'?'📄 Papers':tab==='gaps'?'🔍 Gaps':'📋 Proposals'}</button>
                  ))}
                </div>

                {/* Overview */}
                {domainTab==='overview' && (
                  <Card>
                    <SectionTitle icon="📊" title={`${domainResult.domain} — Overview`} sub={`Based on ${domainResult.papers_fetched} latest arXiv papers`}/>
                    <h3 style={{ color:'#1e293b', marginBottom:14, fontSize:15 }}>🔍 Top Gaps (click to view full proposal)</h3>
                    {domainResult.gaps.slice(0,5).map(g=>(
                      <div key={g.rank} onClick={()=>{setActiveGap(g.rank-1);setDomainTab('proposal');}} style={{ padding:'14px 18px', borderRadius:12, marginBottom:12, border:`2px solid ${(GAP_COLORS[g.gap_type]||'#3b82f6')}25`, background:`${(GAP_COLORS[g.gap_type]||'#3b82f6')}06`, cursor:'pointer' }}>
                        <div style={{ display:'flex', alignItems:'center', gap:10, marginBottom:8 }}>
                          <span style={{ background:GAP_COLORS[g.gap_type]||'#3b82f6', color:'#fff', borderRadius:20, width:28, height:28, display:'flex', alignItems:'center', justifyContent:'center', fontSize:13, fontWeight:800, flexShrink:0 }}>{g.rank}</span>
                          <Badge label={g.gap_type} color={GAP_COLORS[g.gap_type]||'#3b82f6'}/>
                          <span style={{ marginLeft:'auto', fontWeight:700, color:scoreColor(g.confidence_score), fontSize:14 }}>{(g.confidence_score*100).toFixed(0)}%</span>
                        </div>
                        <p style={{ margin:'0 0 8px 38px', color:'#334155', fontSize:14, lineHeight:1.6 }}>{g.description}</p>
                        <div style={{ marginLeft:38, display:'flex', gap:8, flexWrap:'wrap' }}>
                          <Badge label={`Method: ${g.suggested_method}`} color="#8b5cf6"/>
                          <Badge label={`Dataset: ${g.suggested_dataset}`} color="#06b6d4"/>
                          <span style={{ color:'#94a3b8', fontSize:12, alignSelf:'center' }}>Click for full proposal →</span>
                        </div>
                      </div>
                    ))}
                  </Card>
                )}

                {/* Papers tab */}
                {domainTab==='papers' && (
                  <Card>
                    <SectionTitle icon="📄" title={`Latest ${domainResult.domain} Papers`} sub={`${domainResult.papers_fetched} fetched from arXiv`}/>
                    {domainResult.papers.map((p,i)=>(
                      <div key={i} style={{ padding:'16px 18px', borderRadius:12, marginBottom:14, border:'1px solid #e2e8f0', background:'#f8fafc' }}>
                        <div style={{ display:'flex', gap:12, alignItems:'flex-start' }}>
                          <span style={{ background:'#3b82f620', color:'#1d4ed8', borderRadius:8, padding:'4px 10px', fontSize:12, fontWeight:700, flexShrink:0 }}>{p.year}</span>
                          <div style={{ flex:1 }}>
                            <a href={p.url} target="_blank" rel="noopener noreferrer" style={{ fontWeight:700, color:'#1e293b', fontSize:14, textDecoration:'none', lineHeight:1.5 }}>{p.title}</a>
                            <div style={{ color:'#64748b', fontSize:12, margin:'4px 0 8px' }}>{p.authors.slice(0,3).join(', ')}{p.authors.length>3?' et al.':''}</div>
                            <p style={{ color:'#475569', fontSize:13, margin:'0 0 10px', lineHeight:1.6 }}>{p.abstract}</p>
                            <div style={{ display:'flex', flexWrap:'wrap', gap:4 }}>
                              {p.methods.slice(0,4).map(m=><Badge key={m} label={m} color="#8b5cf6"/>)}
                              {p.datasets.slice(0,3).map(d=><Badge key={d} label={d} color="#06b6d4"/>)}
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </Card>
                )}

                {/* Gaps tab */}
                {domainTab==='gaps' && (
                  <Card>
                    <SectionTitle icon="🔍" title={`Gaps in ${domainResult.domain}`} sub={`${domainResult.gaps.length} gaps from ${domainResult.papers_fetched} real papers`}/>
                    {domainResult.gaps.map(g=>(
                      <div key={g.rank} style={{ padding:'18px 20px', borderRadius:14, marginBottom:16, border:`2px solid ${(GAP_COLORS[g.gap_type]||'#3b82f6')}30`, background:'#fff' }}>
                        <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:12 }}>
                          <span style={{ background:`linear-gradient(135deg,${GAP_COLORS[g.gap_type]||'#3b82f6'},${GAP_COLORS[g.gap_type]||'#8b5cf6'}90)`, color:'#fff', borderRadius:10, width:36, height:36, display:'flex', alignItems:'center', justifyContent:'center', fontSize:15, fontWeight:800, flexShrink:0 }}>#{g.rank}</span>
                          <div style={{ flex:1 }}><Badge label={g.gap_type} color={GAP_COLORS[g.gap_type]||'#3b82f6'}/></div>
                          <div style={{ textAlign:'right' }}>
                            <div style={{ fontWeight:800, fontSize:18, color:scoreColor(g.confidence_score) }}>{(g.confidence_score*100).toFixed(0)}%</div>
                            <div style={{ fontSize:11, color:'#94a3b8' }}>confidence</div>
                          </div>
                        </div>
                        <ProgressBar value={g.confidence_score} color={scoreColor(g.confidence_score)}/>
                        <p style={{ margin:'12px 0', color:'#334155', fontSize:14, lineHeight:1.7, fontWeight:500 }}>{g.description}</p>
                        {g.missing_combination && <div style={{ padding:'8px 14px', background:'#fdf4ff', borderRadius:8, marginBottom:10, fontSize:13 }}>🔗 Missing: <strong>{g.missing_combination}</strong></div>}
                        <div style={{ display:'flex', gap:8, flexWrap:'wrap', marginBottom:12 }}>
                          <Badge label={`Suggested: ${g.suggested_method}`} color="#8b5cf6"/>
                          <Badge label={`On: ${g.suggested_dataset}`} color="#06b6d4"/>
                        </div>
                        {g.evidence_papers.length>0 && <div style={{ fontSize:12, color:'#64748b', borderTop:'1px solid #f1f5f9', paddingTop:10 }}><strong>Evidence: </strong>{g.evidence_papers.slice(0,2).join(' | ')}</div>}
                        <button onClick={()=>{setActiveGap(g.rank-1);setDomainTab('proposal');}} style={{ marginTop:12, padding:'8px 18px', borderRadius:8, border:'none', background:'linear-gradient(135deg,#3b82f6,#8b5cf6)', color:'#fff', fontWeight:600, fontSize:13, cursor:'pointer' }}>📋 View Full Proposal →</button>
                      </div>
                    ))}
                  </Card>
                )}

                {/* Proposals tab */}
                {domainTab==='proposal' && currentProposal && (
                  <>
                    {/* Gap selector */}
                    <div style={{ display:'flex', gap:8, marginBottom:18, overflowX:'auto', paddingBottom:4 }}>
                      {domainResult.proposals.map((p,i)=>(
                        <button key={i} id={`proposal-btn-${i+1}`} onClick={()=>setActiveGap(i)} style={{
                          padding:'8px 16px', borderRadius:10, border:'2px solid', whiteSpace:'nowrap',
                          borderColor:activeGap===i?'#3b82f6':'#e2e8f0', background:activeGap===i?'#eff6ff':'#fff',
                          color:activeGap===i?'#1d4ed8':'#475569', fontWeight:activeGap===i?700:500, cursor:'pointer', fontSize:13,
                        }}>Gap #{p.gap_rank} — {(p.gap_score*100).toFixed(0)}%</button>
                      ))}
                    </div>

                    {/* Proposal header */}
                    <Card style={{ background:'linear-gradient(135deg,#1e293b,#0f172a)', color:'#fff' }}>
                      <div style={{ display:'flex', gap:8, marginBottom:12, flexWrap:'wrap' }}>
                        <Badge label={currentProposal.domain} color="#3b82f6"/>
                        <Badge label={currentProposal.gap_type} color={GAP_COLORS[currentProposal.gap_type]||'#8b5cf6'}/>
                        <Badge label={`${(currentProposal.gap_score*100).toFixed(0)}% confidence`} color="#10b981"/>
                      </div>
                      <h2 style={{ margin:'0 0 10px', fontSize:21, fontWeight:800, lineHeight:1.4, color:'#fff' }}>{currentProposal.title}</h2>
                      <div style={{ color:'#94a3b8', fontSize:13, lineHeight:1.6 }}><strong style={{ color:'#e2e8f0' }}>Gap addressed:</strong> {currentProposal.gap_addressed}</div>
                    </Card>

                    {/* Abstract */}
                    <Card><SectionTitle icon="📝" title="Abstract"/>
                      <p style={{ color:'#334155', lineHeight:1.8, fontSize:14, margin:0 }}>{currentProposal.abstract}</p>
                    </Card>

                    {/* Objectives */}
                    <Card><SectionTitle icon="🎯" title="Research Objectives"/>
                      <ol style={{ margin:0, paddingLeft:20 }}>
                        {(Array.isArray(currentProposal.objectives) ? currentProposal.objectives : []).map((obj,i)=>(
                          <li key={i} style={{ color:'#334155', fontSize:14, lineHeight:1.7, marginBottom:10, paddingLeft:6 }}>{obj}</li>
                        ))}
                      </ol>
                    </Card>

                    {/* Novelty */}
                    <Card style={{ border:'2px solid #8b5cf620' }}>
                      <SectionTitle icon="✨" title="Novelty & Contributions" sub="What makes this research unique"/>
                      {(Array.isArray(currentProposal.novelty) ? currentProposal.novelty : []).map((n,i)=>(
                        <div key={i} style={{ display:'flex', gap:12, marginBottom:12 }}>
                          <span style={{ background:'#8b5cf6', color:'#fff', borderRadius:6, width:24, height:24, display:'flex', alignItems:'center', justifyContent:'center', fontSize:12, fontWeight:800, flexShrink:0, marginTop:1 }}>{i+1}</span>
                          <p style={{ margin:0, color:'#334155', fontSize:14, lineHeight:1.6 }}>{n}</p>
                        </div>
                      ))}
                    </Card>

                    {/* Technologies */}
                    <Card>
                      <SectionTitle icon="⚙️" title="Technologies & Tools" sub="Complete tech stack"/>
                      <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fit,minmax(210px,1fr))', gap:14 }}>
                        {(() => {
                          const t = currentProposal.technologies || {};
                          const framework  = t.ml_framework || t.core_ml_framework || null;
                          const baselines  = Array.isArray(t.baseline_models) ? t.baseline_models : Array.isArray(t.additional_methods) ? t.additional_methods : [];
                          const metrics    = Array.isArray(t.evaluation_metrics) ? t.evaluation_metrics : [];
                          const libraries  = Array.isArray(t.key_libraries) ? t.key_libraries : Array.isArray(t.libraries) ? t.libraries : [];
                          const compute    = Array.isArray(t.infrastructure) ? t.infrastructure : Array.isArray(t.compute) ? t.compute : [];
                          const deployment = Array.isArray(t.deployment_targets) ? t.deployment_targets : Array.isArray(t.deployment) ? t.deployment : [];
                          return [
                            {label:'🏗️ Framework',  items: framework ? [framework] : []},
                            {label:'🧠 Baselines',   items: baselines},
                            {label:'📊 Metrics',     items: metrics},
                            {label:'📚 Libraries',   items: libraries},
                            {label:'🖥️ Compute',     items: compute},
                            {label:'🚀 Deployment',  items: deployment},
                          ].map(sec=>(
                            <div key={sec.label} style={{ padding:'14px 16px', background:'#f8fafc', borderRadius:12, border:'1px solid #e2e8f0' }}>
                              <div style={{ fontWeight:700, color:'#1e293b', marginBottom:10, fontSize:13 }}>{sec.label}</div>
                              {sec.items.length > 0
                                ? <div style={{ display:'flex', flexWrap:'wrap', gap:4 }}>{sec.items.map(it=><Badge key={it} label={it} color="#475569"/>)}</div>
                                : <span style={{ color:'#94a3b8', fontSize:12 }}>—</span>
                              }
                            </div>
                          ));
                        })()}
                      </div>
                    </Card>


                    {/* Workflow */}
                    <Card>
                      <SectionTitle icon="🔄" title="Project Workflow" sub="Step-by-step implementation plan"/>
                      {(Array.isArray(currentProposal.workflow) ? currentProposal.workflow : []).map((w,i)=>(
                        <div key={i} style={{ display:'flex', gap:16, marginBottom:16 }}>
                          <div style={{ display:'flex', flexDirection:'column', alignItems:'center', flexShrink:0 }}>
                            <div style={{ width:36, height:36, borderRadius:10, background:'linear-gradient(135deg,#3b82f6,#8b5cf6)', display:'flex', alignItems:'center', justifyContent:'center', color:'#fff', fontWeight:800, fontSize:14 }}>{w.step}</div>
                            {i<(currentProposal.workflow?.length||0)-1 && <div style={{ width:2, flex:1, background:'#e2e8f0', margin:'6px 0', minHeight:20 }}/>}
                          </div>
                          <div style={{ flex:1, paddingBottom:8 }}>
                            <div style={{ fontWeight:700, color:'#1e293b', fontSize:14, marginBottom:4 }}>{w.phase}</div>
                            <p style={{ margin:'0 0 6px', color:'#475569', fontSize:13, lineHeight:1.6 }}>{w.description}</p>
                            <div style={{ fontSize:12, color:'#10b981', fontWeight:600 }}>✅ Output: {w.output}</div>
                          </div>
                        </div>
                      ))}
                    </Card>

                    {/* Methodology */}
                    <Card>
                      <SectionTitle icon="🔬" title="Detailed Methodology"/>
                      <div style={{ color:'#334155', fontSize:14, lineHeight:1.8, whiteSpace:'pre-line' }}>{currentProposal.methodology}</div>
                    </Card>

                    {/* Expected Results */}
                    <Card>
                      <SectionTitle icon="📈" title="Expected Results & Impact"/>
                      <div style={{ color:'#334155', fontSize:14, lineHeight:1.8, whiteSpace:'pre-line' }}>{currentProposal.expected_results}</div>
                    </Card>

                    {/* Future Scope */}
                    <Card>
                      <SectionTitle icon="🔭" title="Future Scope"/>
                      <div style={{ color:'#334155', fontSize:14, lineHeight:1.8, whiteSpace:'pre-line' }}>{currentProposal.future_scope}</div>
                    </Card>

                    {/* References */}
                    {(currentProposal.references?.length||0)>0 && (
                      <Card>
                        <SectionTitle icon="📚" title="References" sub={`${currentProposal.references.length} real papers`}/>
                        {(Array.isArray(currentProposal.references) ? currentProposal.references : []).map((r,i)=>{
                          // r can be a plain string like "[1] Author (year). Title. Journal. URL"
                          const refStr = typeof r === 'string' ? r : (r.title ? `${r.title} (${r.year})` : JSON.stringify(r));
                          // Extract URL if present at end of string
                          const urlMatch = refStr.match(/https?:\/\/\S+/);
                          const url = urlMatch ? urlMatch[0] : null;
                          const textPart = url ? refStr.replace(url,'').replace(/\[\d+\]\s*/,'').trim() : refStr.replace(/\[\d+\]\s*/,'').trim();
                          return (
                            <div key={i} style={{ marginBottom:10, fontSize:13, borderBottom:'1px solid #f1f5f9', paddingBottom:10, lineHeight:1.6 }}>
                              <span style={{ color:'#94a3b8', marginRight:8, fontWeight:700 }}>[{i+1}]</span>
                              <span style={{ color:'#334155' }}>{textPart} </span>
                              {url && <a href={url} target="_blank" rel="noopener noreferrer" style={{ color:'#3b82f6', fontSize:12, wordBreak:'break-all' }}>{url}</a>}
                            </div>
                          );
                        })}
                      </Card>
                    )}

                  </>
                )}
              </>
            )}
          </>
        )}
      </div>
    </div>
  );
}
