export const API_BASE_URL=(import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/,"");
export const asset=(path)=>path?API_BASE_URL+path:"";
async function request(path,options={}){
  const r=await fetch(asset(path),options);
  if(!r.ok){let body;try{body=await r.json();}catch{};throw new Error(typeof body?.detail==="string"?body.detail:"HTTP "+r.status);}
  return r.json();
}
const post=(path,body)=>request(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
export const modelProfile=()=>request("/api/model-profile");
export const health=()=>request("/health");
export const jobs=()=>request("/api/jobs");
export const job=id=>request("/api/jobs/"+id);
export const results=id=>request("/api/jobs/"+id+"/results");
export async function start(file,confidence,bunchContext,profileHash,targetScope){
  const form=new FormData();form.append("file",file);form.append("confidence",confidence);form.append("bunch_context",bunchContext);if(profileHash)form.append("profile_sha256",profileHash);
  if(targetScope)form.append("target_scope",JSON.stringify(targetScope));
  return request("/api/jobs",{method:"POST",body:form});
}
export const feedback=(id,body)=>post("/api/jobs/"+id+"/feedback",body);
export const appFeedback=body=>post("/api/feedback",body);
export const reviews=()=>request("/api/feedback");
export const annotations=(id,frame)=>request("/api/jobs/"+id+"/annotations/"+frame);
export const saveAnnotations=(id,body)=>post("/api/jobs/"+id+"/annotations",body);

export const storageUsage=()=>request("/api/storage");
export const removeJob=id=>request("/api/jobs/"+id+"?confirm=true",{method:"DELETE"});
