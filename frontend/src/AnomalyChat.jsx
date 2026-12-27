import React,{useEffect,useRef,useState} from 'react';
const START={role:'assistant',answer:'Hello! I can explain this analysis using actual log evidence and SHAP contributions. Ask a question or select a suggestion.'};
const RUN_PROMPTS=['Summarize this analysis','What are the most important features?','Show the highest-risk event','What is SHAP?'];
const EVENT_PROMPTS=['Why is this event unusual?','What does its score mean?','What should I investigate?','What does the source IP mean?'];
export default function AnomalyChat({run,selectedEvent,open,setOpen}){
  const [messages,setMessages]=useState([START]),[question,setQuestion]=useState(''),[busy,setBusy]=useState(false),[eventContext,setEventContext]=useState(null),[suggestions,setSuggestions]=useState(RUN_PROMPTS);
  const logRef=useRef(null),requestId=useRef(0);
  useEffect(()=>{
    requestId.current++;setBusy(false);setEventContext(selectedEvent?{id:selectedEvent.event_id,label:selectedEvent.api+' / '+selectedEvent.user}:null);
    setMessages([selectedEvent?{role:'assistant',answer:'I am ready to explain the selected '+selectedEvent.api+' event. Ask what made it unusual, what the score means, or what to investigate.'}:START]);
    setSuggestions(selectedEvent?EVENT_PROMPTS:RUN_PROMPTS);setQuestion('');
  },[run.id,selectedEvent?.event_id]);
  useEffect(()=>{if(logRef.current)logRef.current.scrollTop=logRef.current.scrollHeight},[messages,busy,open]);
  const clearContext=()=>{requestId.current++;setBusy(false);setEventContext(null);setMessages([START]);setSuggestions(RUN_PROMPTS);setQuestion('')};
  async function ask(value){
    const text=value.trim();if(!text||busy)return;
    const token=++requestId.current;setQuestion('');setMessages(m=>[...m,{role:'user',answer:text}]);setBusy(true);
    try{
      const res=await fetch('/api/runs/'+encodeURIComponent(run.id)+'/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:text,event_id:eventContext?.id||null,history:messages.filter(m=>m.role==="user").slice(-2).map(m=>m.answer)})});
      const a=await res.json();if(!res.ok)throw Error(typeof a.detail==='string'?a.detail:'Could not answer the question.');
      if(token!==requestId.current)return;
      setMessages(m=>[...m,{role:'assistant',...a}]);setSuggestions(a.suggestions?.length?a.suggestions:(eventContext?EVENT_PROMPTS:RUN_PROMPTS));
      if(a.event_id&&a.event_id!==eventContext?.id)setEventContext({id:a.event_id,label:a.event_id});
    }catch(e){if(token===requestId.current)setMessages(m=>[...m,{role:'assistant',answer:'I could not retrieve the evidence. '+e.message}])}
    finally{if(token===requestId.current)setBusy(false)}
  }
  return <>
    {!open&&<button className="chat-launch" onClick={()=>setOpen(true)} aria-label="Open Ask XAI chatbot"><span className="chat-logo">XAI</span> Ask XAI</button>}
    {open&&<section className="chat-panel" aria-label="Ask XAI chatbot">
      <div className="chat-head"><div className="chat-logo">XAI</div><div><strong>Ask XAI</strong><small>Local Qwen3 + verified SHAP evidence</small></div><button onClick={()=>setOpen(false)} aria-label="Close chatbot">Close</button></div>
      <div className="chat-context"><div><small>CONTEXT</small><strong>{eventContext?.label||'Analysis overview'}</strong></div>{eventContext&&<button onClick={clearContext}>Use run overview</button>}</div>
      <div className="chat-log" ref={logRef} role="log" aria-live="polite">
        {messages.map((m,i)=><div key={i} className={'chat-message '+m.role}><small>{m.role==='user'?'You':'Ask XAI'}</small><div>{m.llm_answer||m.answer}</div>{m.llm_answer&&<><small>Qwen3 local | AI-generated interpretation, check verified facts</small><details className="chat-evidence"><summary>Verified answer (original)</summary><div>{m.answer}</div></details><details className="chat-evidence"><summary>Facts cited by Qwen3</summary><ul>{(m.llm_evidence||[]).map((e,j)=><li key={j}>{e}</li>)}</ul></details></>}{m.llm_status&&m.llm_status!=="generated"&&<small>Verified evidence fallback</small>}{m.evidence?.length>0&&<details className="chat-evidence"><summary>Evidence ({m.evidence.length})</summary><ul>{m.evidence.map((e,j)=><li key={j}>{e}</li>)}</ul></details>}</div>)}
        {busy&&<div className="chat-message assistant">Reading evidence; local model may take a moment...</div>}
      </div>
      <div className="chat-suggestions">{suggestions.slice(0,4).map(q=><button key={q} disabled={busy} onClick={()=>ask(q)}>{q}</button>)}</div>
      <form className="chat-form" onSubmit={e=>{e.preventDefault();ask(question)}}><input aria-label="Question for Ask XAI" placeholder="Ask about the anomaly..." maxLength={500} value={question} onChange={e=>setQuestion(e.target.value)} disabled={busy}/><button className="primary" disabled={busy||!question.trim()}>Send</button></form>
      <p className="chat-note">Local model. Original computed evidence is always available. Flags are not proof of an attack.</p>
    </section>}
  </>;
}
