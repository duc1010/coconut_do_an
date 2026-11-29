export default function ModelInfo({model:m}){
 if(!m)return null;
 const e=m.execution,p=m.profile;
 return <details className="cv-editor"><summary>Model configuration / provenance · {m.revision||m.version||"Legacy / unknown"}</summary>
 <p>{m.detection_model||"Detector"} {m.det_size??"—"} px · {m.classification_model||"Classifier"} {m.cls_size??"—"} px · Re-ID {m.reid_threshold??"—"}</p>
 <p>Confidence {m.confidence??"—"} · Bunch context {m.bunch_context==null?"unknown":m.bunch_context?"on":"off"} · Device {m.resolved_device||"not recorded"}</p>
 {p&&<p>Context weights: {(1-p.bunch_context.context_weight).toFixed(2)} individual / {p.bunch_context.context_weight.toFixed(2)} context</p>}
 <p>Metadata source: {m.origin} · Verification: {e?.status||"not recorded"}</p>
 <div style={{overflowWrap:"anywhere"}}><small>Profile SHA-256: {m.profile_sha256||"not recorded"}<br/>Detector: {e?.detection?.path||p?.detection.weights||m.detection_weights||"unknown"}<br/>SHA-256: {e?.detection?.sha256||"not recorded"}<br/>Classifier: {e?.classification?.path||p?.classification.weights||m.classification_weights||"unknown"}<br/>SHA-256: {e?.classification?.sha256||"not recorded"}<br/>Pipeline source SHA-256: {e?.pipeline_source_sha256||"not recorded"}</small></div>
 {p&&<details><summary>Full submitted configuration</summary><pre style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere"}}>{JSON.stringify(p,null,2)}</pre></details>}
 </details>
}
