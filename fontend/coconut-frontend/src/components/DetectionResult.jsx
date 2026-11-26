import {useState} from "react";
import {asset,feedback} from "../services/api.js";
import GroundTruthEditor from "./GroundTruthEditor.jsx";
export default function DetectionResult({id,data}){
 const {summary:s,processing:p,objects,frames}=data;
 const [frame,setFrame]=useState(1),[filter,setFilter]=useState("all"),[vote,setVote]=useState(""),[comment,setComment]=useState(""),[msg,setMsg]=useState("");
 const row=frames.find(x=>Number(x.frame)===frame)||frames[0];
 const path=(relative)=>asset("/api/jobs/"+id+"/files/"+relative);
 const stats=[["Mature fruit",s.mature_coconut_unique],["Young fruit",s.young_coconut_unique],["Flower structures",s.coconut_flower_structures_unique],["Uncertain IDs",s.uncertain_global_ids]];
 async function submit(){try{await feedback(id,{vote,comment});setMsg("Feedback saved to database.");setVote("");setComment("");}catch(e){setMsg(e.message)}}
 return <section className="cv-results"><div className="uav-panel"><h2>Analysis results</h2><p className="muted">Visible-object estimates, not validated biological yield or number of palms.</p>
 <div className="cv-kpis">{stats.map(([label,value])=><div key={label}><span>{label}</span><strong>{value??"—"}</strong></div>)}</div>
 <p>Local IDs: {s.local_track_ids_classified} · Global IDs: {s.global_ids_classified} · Re-ID merges: {s.auto_merges_executed} · Frames: {p.decoded_frames} · Processing: {p.stage_seconds?.total??"—"} s</p>
 <video className="cv-video" src={asset(data.video_url)} controls preload="metadata"/>{!data.browser_encoded&&<p className="muted">Original codec may not play in this browser; use frame viewer or download.</p>}
 <div className="cv-links"><a href={asset(data.video_url)} download>Download video</a><a href={asset(data.csv_url)} download>Yield CSV</a><a href={asset(data.gallery_url)} target="_blank" rel="noreferrer">Re-ID evidence</a></div>
 <p>Nominal harvest windows: 1–2 months: {s.harvest_1_to_2_months_nominal_fruits} fruit; 3–4 months: {s.harvest_3_to_4_months_nominal_fruits} fruit. Planning assumptions only; flowers excluded.</p></div>
 <section className="uav-panel"><h2>Global ID gallery ({objects.length})</h2><select value={filter} onChange={e=>setFilter(e.target.value)}>{["all","mature_coconut","young_coconut","coconut_flower","uncertain"].map(x=><option key={x}>{x}</option>)}</select>
 <div className="cv-gallery">{objects.filter(o=>filter==="all"||o.final_class===filter).map(o=><article key={o.global_id}>{o.image_url?<img src={asset(o.image_url)} alt={o.global_id} loading="lazy"/>:<p>No crop</p>}<strong>{o.global_id}</strong><span>{o.final_class}</span><small>Score: {o.class_confidence} · Local: {o.local_track_ids}</small><small>{o.status}</small></article>)}</div></section>
 {row&&<section className="uav-panel"><h2>Frame inspection</h2><label>Frame {row.frame} / {frames.length}<input type="range" min="1" max={frames.length} value={frame} onChange={e=>setFrame(+e.target.value)}/></label><div className="cv-compare">{[["Original",row.raw_image],["Detection",row.detection_image],["Final tracking",row.annotated_image]].map(([label,url])=><div key={label}><h3>{label}</h3>{url&&<img src={path(url)} alt={label}/>}</div>)}</div>
 <p>Accepted: {row.accepted} · Raw detections: {row.raw_detections} · Drawn boxes: {row.drawn_boxes} · Interpolated: {row.interpolated_boxes}</p>
 <GroundTruthEditor key={id+":"+row.frame} id={id} frame={Number(row.frame)} image={path(row.raw_image)}/></section>}
 <section className="uav-panel"><h2>Prediction feedback</h2><div className="cv-links"><button onClick={()=>setVote("correct")} aria-pressed={vote==="correct"}>Correct</button><button onClick={()=>setVote("incorrect")} aria-pressed={vote==="incorrect"}>Incorrect</button></div><textarea value={comment} onChange={e=>setComment(e.target.value)} maxLength={1000} placeholder="Describe errors"/><button className="uav-primary-button" disabled={!vote} onClick={submit}>Save feedback</button><p role="status">{msg}</p></section></section>
}
