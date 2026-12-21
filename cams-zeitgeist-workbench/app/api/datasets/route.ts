import { env } from "cloudflare:workers";
export const dynamic="force-dynamic";
export async function GET(req:Request){
 try {
 const id=new URL(req.url).searchParams.get("id");
 if(id){if(!/^[a-zA-Z0-9_-]{1,90}$/.test(id)) return Response.json({error:"Invalid ID"},{status:400});
 const obj=await env.BUCKET!.get("datasets/"+id+".json");if(!obj)return Response.json({error:"Dataset not found"},{status:404});
 return new Response(obj.body,{headers:{"content-type":"application/json","cache-control":"private, no-store"}})}
 const all=await env.DB!.prepare("SELECT payload FROM records WHERE kind='dataset' ORDER BY created DESC").all<{payload:string}>();
 return Response.json(all.results.map(x=>JSON.parse(x.payload)));
 }catch(e){return Response.json({error:"Unable to load datasets."},{status:500})}
}
export async function POST(req:Request){
 try {
 const body=await req.json() as any;const {meta,data}=body;
 if(!meta || !data || !meta.id || !/^[a-zA-Z0-9_-]{1,90}$/.test(meta.id) || !Array.isArray(data.rows) || !data.rows.length || data.rows.length>50000 || !meta.society) return Response.json({error:"Invalid dataset."},{status:400});
 const payload=JSON.stringify(data);if(payload.length>12000000) return Response.json({error:"Dataset exceeds 12 MB."},{status:413});
 const old=await env.DB!.prepare("SELECT id FROM records WHERE id=?").bind(meta.id).first();if(old)return Response.json({error:"Dataset ID already exists."},{status:409});
 await env.BUCKET!.put("datasets/"+meta.id+".json",payload,{httpMetadata:{contentType:"application/json"}});
 await env.DB!.prepare("INSERT INTO records (id,kind,created,payload) VALUES (?,?,?,?)").bind(meta.id,"dataset",meta.created,JSON.stringify({...meta,kind:"dataset"})).run();
 return Response.json({saved:true});
 }catch(e){return Response.json({error:"Dataset was not registered; retry with a new version."},{status:500})}
}
