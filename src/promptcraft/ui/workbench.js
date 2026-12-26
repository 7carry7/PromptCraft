const $ = id => element.querySelector('#'+id);
const show = (id, on=true) => { $(id).hidden = !on; };
const value = id => $(id).value.trim();
const node = (tag, text, cls='') => {
  const n = document.createElement(tag);
  n.textContent = text;
  n.className = cls;
  return n;
};
let timer;
function notice(text) {
  clearTimeout(timer);
  $('message').textContent = text;
  show('message', !!text);
  if (text) timer = setTimeout(()=>show('message',false), 6000);
}
let busy = false;
function handle(fn) {
  return async () => {
    if (busy) return;
    busy = true;
    try { await fn(); }
    catch (e) { notice(e.message); }
    finally { busy = false; }
  };
}
const button = (label, fn) => {
  const b = node('button',label);
  b.onclick = handle(fn);
  return b;
};
async function api(path, data, method = data ? 'POST' : 'GET') {
  const waiting = data?.version && data.version!=='B1' && !data.preview;
  if(waiting) {
    notice('正在运行 '+data.version+'，首次加载需要一些时间…');
    clearTimeout(timer);
  }
  const response = await fetch('/pc/'+path, {
    headers:{'Content-Type':'application/json', 'X-PromptCraft':'1'},
    method, body:data ? JSON.stringify(data) : undefined
  });
  const result = await response.json();
  if(waiting) notice('');
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '请核对输入的格式与范围。');
  return result;
}
function download(text, ext) {
  const link = node('a','');
  link.href = URL.createObjectURL(new Blob([text], {type:'text/plain;charset=utf-8'}));
  link.download = 'PromptCraft-'+scene+'-'+Date.now()+'.'+ext;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href), 3000);
}

let scene, current, stack=[], copies=[], initial, started, pending, since, intervals=[], prior, serial=0;
const recent = {};
const prefKeys = ['ratio','language','profile','amount','count','style'];
const prefName = ()=>'promptcraft.'+scene;
function preferences() {
  for(const id of prefKeys) $(id).value = '';
  const prefs=JSON.parse(localStorage.getItem(prefName())||'{}');
  const defaults={ratio:scene==='ppt'?'16:9':'9:16', amount:scene==='ppt'?'8':'15',
    count:scene==='ppt'?'可选':'3',style:'跟随预设',profile:'通用'};
  for (const [id,fallback] of Object.entries(defaults)) $(id).placeholder=prefs[id]||fallback;
  $('language').options[0].textContent=prefs.language==='en'?'预设 · 英文':prefs.language==='zh'?'预设 · 中文':'跟随预设';
}
function clearVersion() {
  current = pending = initial = prior = null;
  started = since = 0;
  intervals = []; stack = []; copies = [];
  for (const id of ['question','output','diff','feedback']) show(id,false);
  for (const id of ['instruction','reason','manual','pasted','comment','reworks','old']) $(id).value='';
  $('editor').open = false;
}
function select(s) {
  if (s === scene) return;
  scene=s;
  localStorage.setItem('promptcraft.scene',s);
  clearVersion(); notice('');
  const ppt=s==='ppt';
  for (const id of ['ppt','ad_video']) $(id).setAttribute('aria-pressed',String(s===id));
  $('heading').textContent=ppt?'这次想讲什么？':'这次想展示什么？';
  $('brief').placeholder=ppt?'例如，下周组会讲一篇关于迁移学习的论文，8 分钟 6 页，重点检查有没有数据泄露。':'例如，给图里的哑光黑保温杯做 15 秒竖屏广告，突出单手开盖，通勤场景，不露脸。';
  $('amountLabel').textContent=ppt?'总页数':'时长（秒）';
  $('countLabel').textContent=ppt?'汇报分钟数':'镜头数';
  $('quick').textContent=ppt?'强化图表':'减少镜头运动';
  $('instruction').placeholder=ppt?'如 第 4 页换成表格':'如 只改第二个镜头，减少镜头运动';
  for (const id of ['brief','materials','attachment','forbidden']) $(id).value='';
  $('action').value='create';
  show('prior',false);
  $('history').checked=$('training').checked=false;
  $('training').disabled=true;
  preferences();
}
function settings(on) { show('options',on); $('caret').textContent=on?'⌃':'⌄'; }
function toConfig(values) {
  const c={};
  if(values.language) c.language=values.language;
  if(values.style) c.style=values.style;
  if(values.profile) c.target_profile=values.profile;
  if(values.ratio) c.aspect_ratio=values.ratio;
  if(values.amount) c[scene==='ppt'?'pages':'duration_s']=Number(values.amount);
  if(values.count) c[scene==='ppt'?'minutes':'shot_count']=Number(values.count);
  return c;
}
const fields = ()=>Object.fromEntries(prefKeys.map(id=>[id,value(id)]));
function request() {
  const req={scene,brief:value('brief'),action:value('action')};
  if(req.action==='create' && /只改|第.+(换成|改成|修改)/.test(req.brief)) req.action='revise';
  if(req.action!=='create') {
    if(value('old')) req.old_text=value('old');
    else if(prior || req.action==='revise' && current) req.previous=(prior||current).result;
  }
  if(req.action!=='revise') {
    req.constraints=toConfig(fields());
    req.preferences=toConfig(JSON.parse(localStorage.getItem(prefName())||'{}'));
    req.materials=[];
    if(value('materials')) req.materials.push({id:'资料',mode:'inline_text',description:value('materials')});
    if(value('attachment')) req.materials.push({id:'附件',mode:'downstream_attachment',description:value('attachment')});
    req.forbidden=value('forbidden').split(/[、，,；]/).filter(Boolean);
  }
  return req;
}
function payload(req, parent, reason) {
  return {request:req,version:value('version'),base:value('base'),parent:parent?.version,history:parent?parent.history:$('history').checked,
    training:$('training').checked,started:started||Date.now(),reason,intervals:parent?intervals:[]};
}
function ask(r,data,editing) {
  show('question');
  if(!editing) show('output',false);
  $('q').textContent=r.questions.join(' ');
  $('choices').replaceChildren();
  $('sample').textContent=r.blocks.length ? '填空预览 · '+r.blocks[0].text : '';
  r.choices.forEach((option,i)=>$('choices').append(button(option,async()=>{
    if(option==='取消') {show('question',false);return;}
    if(option==='修改需求中的数值') return $('brief').focus();
    if(option==='调整本次设置') {settings(true);$('amount').focus();return;}
    if(option==='确认修改') data.request.confirmed_scope=true;
    else data.request.choice=i+1;
    await submit(data,editing);
  })));
  if(r.blocks.length) $('choices').append(button('跳过，生成填空稿',async()=>{
    data.request.skip=true; await submit(data,editing);
  }));
  if(!data.request.previous && data.request.action!=='create') {
    settings(true); $('action').value=data.request.action;show('prior');
  }
  $('question').scrollIntoView({block:'nearest'});
}
async function submit(data, editing=false) {
  show('question',false);
  if(!editing) return save(data);
  const draft=await api('generate',data);
  if(draft.result.status==='clarify') return ask(draft.result,data,editing);
  previewChanges(draft,data);
}
function previewChanges(draft,data) {
    const changes=$('changes');
    changes.replaceChildren();
    const next=draft.result.blocks, old=current.result.blocks;
    for (const [from,to,cls,prefix] of [[old,next,'before','原文'],[next,old,'after','改后']]) {
      for(const b of from.filter(b=>!to.some(a=>a.id===b.id && a.text===b.text))) {
        changes.append(node('pre',prefix+' · '+b.title+'\n'+b.text,cls));
      }
    }
    if(!changes.children.length) {
      show('diff',false);
      notice(draft.result.status==='draft'?draft.result.notes.at(-1):'正文未发生变化，可直接手动编辑。');
      $('editor').open=true;
      $('instruction').value='';
      $('manual').focus();
      return;
    }
    pending={...data,preview:draft.preview};
    show('diff'); $('editor').open=true;
    $('diff').scrollIntoView({block:'nearest'});
}
async function save(data) {
  const saved=await api('save',data);
  if(saved.result.status==='clarify') return ask(saved.result,data,!!data.parent);
  if(data.parent) stack.push(current);
  else {
    stack=[];copies=[];initial=data.request;serial=0;
    $('history').checked=$('training').checked=false;
    $('training').disabled=true;
    $('feedback').open=false;
    settings(false);
  }
  current={...saved,history:data.history,number:++serial};
  recent[scene]=current;
  started=0; intervals=[]; pending=null;
  draw();
  $('output').scrollIntoView({block:'start',behavior:'smooth'});
}
function resetEditor() {
  const b=current.result.blocks[$('target').selectedIndex];
  $('manual').value=b.text;
  $('instruction').value=$('reason').value='';
  since=0; pending=null; show('diff',false);
}
function draw() {
  const r=current.result;
  show('output');show('question',false);
  $('state').textContent=(r.status==='ready'?'制作指令':'待完善草稿')+' · V'+current.number;
  $('notes').textContent=[r.assumptions.join(' · '),...r.notes,r.subtitle?'后期字幕建议 · '+r.subtitle:'',
    current.history?'此条已开启本地历史。':'本次正文仅保留在会话中。'].filter(Boolean).join('\n');
  $('undo').disabled=!stack.length;
  $('global').textContent=r.blocks.length===1 && scene==='ad_video'?'':r.global;
  $('blocks').replaceChildren(); $('target').replaceChildren();
  r.blocks.forEach((b,i)=>{
    const section=node('div','','part'), row=node('div','','row');
    const title=current.labels[i]+' · '+b.title;
    const line=current.text.split('\n').find(t=>t.startsWith(current.labels[i]+' · '));
    row.append(node('h3',line||title),node('span','','grow'));
    row.append(button('编辑',()=>{
      $('target').selectedIndex=i;resetEditor();$('editor').open=true;
      $('editor').scrollIntoView({block:'nearest'});$('manual').focus();
    }));
    if(scene==='ad_video') row.append(button('复制此镜',()=>copy(b)));
    section.append(row,node('pre',b.text)); $('blocks').append(section);
    $('target').add(new Option(title,b.id));
  });
  $('editor').open=false;
  resetEditor();show('feedback',!!copies.length);
}
function endEdit() {
  if(since) intervals.push([since,Date.now()]);
  since=0;
}
async function preview() {
  endEdit();
  const b=current.result.blocks[$('target').selectedIndex];
  const req={scene,action:'revise',brief:value('instruction'),edit_ids:[b.id],previous:current.result};
  if(value('manual')!==b.text) {
    if(req.brief) throw new Error('手动编辑与快捷要求请分两次应用。');
    req.replacement=value('manual');
  } else if(!req.brief) throw new Error('请先编辑正文或填写修改要求。');
  await submit(payload(req,current,value('reason')||req.brief||'手动编辑'),true);
}
function copyFields() {
  const item=copies[$('copies').selectedIndex];
  $('pasted').value=item.pasted||'';$('comment').value=item.feedback||'';
  $('reworks').value=item.reworks??'';
  show('sensitive',current.history);
}
function listCopies() {
  $('copies').replaceChildren();
  for(const c of copies) $('copies').add(new Option(c.label+(c.confirmed?' · 已确认':' · 未确认'),c.id));
  if(copies.length) copyFields();
}
async function copy(block) {
  await navigator.clipboard.writeText(block?block.text:current.text);
  const result=await api('copy',{version:current.version,block:block?.id});
  copies.unshift({id:result.id,label:'V'+current.number+' · '+(block?'镜头 '+block.id.slice(1):'全部')+' · '+new Date().toLocaleTimeString()});
  listCopies();show('feedback');$('feedback').open=true;
  notice('已复制，可在下方确认可用。');
}
async function confirmUse() {
  const i=$('copies').selectedIndex, item=copies[i];
  const data={id:item.id,feedback:value('comment'),pasted:value('pasted'),reworks:value('reworks')?Number(value('reworks')):null};
  await api('confirm',data);
  Object.assign(item,data,{confirmed:true});listCopies();$('copies').selectedIndex=i;copyFields();
  notice('已关联到 '+item.label);
}
async function restore(path) {
  const record=await api(path);
  select(record.scene);clearVersion();
  $('brief').value=record.versions[0].request.brief;
  initial=record.versions[0].request;
  const versions={};
  record.versions.forEach((v,i)=>{
    versions[v.id]={version:v.id,result:v.result,text:v.text,labels:v.labels,session:record.id,parent:v.parent,history:true,number:i+1};
    for(const c of v.copies) copies.unshift({...c,label:'V'+(i+1)+' · '+(c.block?'镜头 '+c.block.slice(1):'全部')+' · '+new Date(c.copied).toLocaleTimeString()});
  });
  serial=record.versions.length;
  current=versions[record.active_version];
  for(let v=current;v;v=versions[v.parent]) {
    if(v!==current) stack.unshift(v);
  }
  recent[scene]=current;
  $('library').close(); draw();listCopies();$('output').scrollIntoView({block:'start'});
}
async function library() {
  const items=await api('history');
  $('items').replaceChildren();
  if(!items.length) $('items').append(node('p','暂无记录。在资料与设置中开启后，可在这里找回原稿。'));
  for(const item of items) {
    const row=node('div','','row'), path='history/'+item.id;
    row.append(node('strong',(item.scene==='ppt'?'PPT':'广告视频')+' · '+new Date(item.started).toLocaleString()));
    row.append(button('打开',()=>restore(path)), button('导出',async()=>download(JSON.stringify(await api(path),null,2),'json')),
      button(item.training?'撤销训练授权':'允许训练',async()=>{
        await api(path+'?allowed='+(!item.training),null,'PUT');await library();
      }),button('删除',async()=>{
        if(!window.confirm('删除本条请求、所有版本与反馈？已下载的文件需另行处理。')) return;
        await api(path,null,'DELETE');
        if(recent[item.scene]?.session===item.id) delete recent[item.scene];
        if(current?.session===item.id) {clearVersion();$('brief').value='';}
        await library();
      }));
    $('items').append(row);
  }
  if(!$('library').open) $('library').showModal();
}

for(const s of ['ppt','ad_video']) $(s).onclick=handle(()=>select(s));
$('settings').onclick=()=>settings($('options').hidden);
$('action').onchange=()=>show('prior',value('action')!=='create');
$('recent').onclick=()=>{
  prior=recent[scene];
  if(!prior) return notice('本场景暂无结果，可在历史记录中打开旧稿。');
  $('old').value='';notice('已选择最近一次结果。');
};
$('remember').onclick=()=>{
  localStorage.setItem(prefName(),JSON.stringify(fields()));preferences();
  notice('当前参数已存为个人预设，需求中的明确条件优先。');
};
$('reset').onclick=()=>{localStorage.removeItem(prefName());preferences();notice('个人预设已清除。');};
$('history').onchange=()=>{
  $('training').disabled=!$('history').checked;$('training').checked=false;
};
for (const id of ['brief','materials','attachment','old','forbidden',...prefKeys]) {
  $(id).oninput=()=>{started ||= Date.now();show('question',false);};
}
$('generate').onclick=handle(async()=>{
  const req=request();
  const edit=!!current && req.action==='revise' && req.previous===current.result;
  await submit(payload(req,edit?current:null,req.brief),edit);
});
$('retry').onclick=handle(()=>submit(payload(initial,current,'重试')));
$('undo').onclick=handle(async()=>{
  if(!stack.length) return;
  await api('history/'+current.session+'/active/'+stack.at(-1).version,null,'PUT');
  current=stack.pop();recent[scene]=current;draw();
});
$('copy').onclick=handle(()=>copy());
$('target').onchange=resetEditor;
$('manual').oninput=()=>{since ||= Date.now();show('diff',false);};
$('manual').onblur=endEdit;
$('instruction').oninput=()=>show('diff',false);
for(const id of ['quick','short']) $(id).onclick=handle(()=>{
  $('instruction').value=$(id).textContent;
  return preview();
});
$('preview').onclick=handle(preview);
$('apply').onclick=handle(()=>save(pending));
$('cancel').onclick=resetEditor;
$('confirm').onclick=handle(confirmUse);
$('copies').onchange=copyFields;
for(const ext of ['txt','md']) $(ext).onclick=()=>download(current.text+'\n',ext);
$('records').onclick=handle(library);
$('close').onclick=()=>$('library').close();
select(localStorage.getItem('promptcraft.scene')==='ad_video'?'ad_video':'ppt');
