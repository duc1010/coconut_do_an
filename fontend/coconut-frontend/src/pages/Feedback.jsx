import {useEffect,useState} from "react";
import {appFeedback,reviews} from "../services/api.js";
export default function Feedback(){const [rating,setRating]=useState(5),[comment,setComment]=useState(""),[rows,setRows]=useState([]),[msg,setMsg]=useState("");
async function load(){try{setRows(await reviews())}catch(e){setMsg(e.message)}}
useEffect(()=>{load()},[]);
async function save(e){e.preventDefault();try{await appFeedback({rating,comment});setComment("");setMsg("Saved to database.");await load()}catch(e){setMsg(e.message)}}
return <div className="uav-panel"><div className="eyebrow">COCONUTVISION / USER FEEDBACK</div><h1>Feedback Center</h1><form onSubmit={save}><label>Experience rating <select value={rating} onChange={e=>setRating(+e.target.value)}>{[1,2,3,4,5].map(n=><option key={n}>{n}</option>)}</select></label><textarea value={comment} onChange={e=>setComment(e.target.value)} maxLength={1000} placeholder="Comments"/><button className="uav-primary-button">Submit feedback</button></form><p role="status">{msg}</p><h2>Stored reviews</h2>{rows.map(r=><article key={r.id}><strong>{r.kind} · {r.vote||r.rating+"/5"}</strong><p>{r.comment}</p><small>{r.job_id||"Application"} · {new Date(r.created_at).toLocaleString()}</small><hr/></article>)}</div>}
