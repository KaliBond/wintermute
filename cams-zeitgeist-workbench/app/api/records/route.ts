import { env } from "cloudflare:workers";
export const dynamic = "force-dynamic";
export async function GET(){
 try{
 const all=await env.DB!.prepare("SELECT payload FROM records ORDER BY created DESC").all<{payload:string}>();
 return Response.json(all.results.map(x=>JSON.parse(x.payload)));
 }catch(e){return Response.json({error:"Unable to load saved records."},{status:500})}
}
export async function POST(req:Request){
 try{
 const item=await req.json() as any;
 if(!item || !["reading","triptych","note"].includes(item.kind) || typeof item.id!=="string" || !/^[a-zA-Z0-9_-]{1,90}$/.test(item.id) || typeof item.created!=="string" || !item.datasetId) return Response.json({error:"Invalid research record."},{status:400});
 const payload=JSON.stringify(item);if(payload.length>200000) return Response.json({error:"Record exceeds 200 KB."},{status:413});
 await env.DB!.prepare("INSERT INTO records (id,kind,created,payload) VALUES (?,?,?,?)").bind(item.id,item.kind,item.created,payload).run();
 return Response.json({saved:true});
 }catch(e){return Response.json({error:"The record could not be saved. Existing versions have not been changed."},{status:500})}
}
