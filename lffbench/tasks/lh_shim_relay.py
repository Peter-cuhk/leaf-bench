"""Shared support tool transferred between two trays; retain the first placement.

The single handled wedge raises either gravity-hinged tray through collision.
A shallow pocket retains cargo after the wedge is removed; a flat placement slides.
Guide rails reject a sideways wedge. No latch/event-driven forces or pose writes.
"""
import numpy as np
import copy
import xml.etree.ElementTree as ET
from .. import envs
from ..bddl import write_bddl
from ..objects import box_xml,register_generated,_wrap,_fmt
from ..skills import Skills
from ..task_base import LFFTask,register_task

CARGO=('cargo_red_1','cargo_blue_1');WEDGE='wedge_1';H=.018
def safe_list(v):return v.round(4).tolist()

def visible(xml):
 root=ET.fromstring(xml)
 for body in root.findall('.//body'):
  for g in list(body.findall('geom')):
   if g.get('group')=='0':
    v=copy.deepcopy(g);v.attrib.pop('name',None);v.set('mass','0');v.set('group','1');v.set('contype','0');v.set('conaffinity','0');body.append(v)
 return ET.tostring(root,encoding='unicode')

def platform_xml(name):
 parts=['<geom type="box" pos="0 -.012 .052" size=".08 .012 .052" rgba=".45 .45 .5 1" group="0"/>']
 # Two guide rails below the platform; only a narrow longitudinal wedge passes.
 for k,y in enumerate((.075,.145)):parts.append(f'<geom name="guide{k}" type="box" pos="-.015 {y} .020" size=".075 .005 .02" rgba=".38 .4 .44 1" group="0"/>')
 b=['<joint name="hinge" type="hinge" axis="-1 0 0" range="0 18" damping=".2"/>',
    '<inertial pos="0 .08 0" mass=".15" diaginertia=".0004 .0003 .0006"/>',
    '<geom name="board" type="box" pos="0 .08 0" size=".075 .075 .006" friction=".07 .005 .0001" rgba=".68 .49 .3 1" group="0"/>']
 # Raised pocket walls: actual support, not a hidden success predicate.
 for pos,size in [((.030,.040,.018),(.029,.004,.012)),((.030,.100,.018),(.029,.004,.012)),((.001,.070,.018),(.004,.026,.012)),((.059,.070,.018),(.004,.026,.012))]:
  b.append(f'<geom type="box" pos="{_fmt(pos)}" size="{_fmt(size)}" friction=".1 .005 .0001" rgba=".35 .48 .32 1" group="0"/>')
 return '<mujoco><compiler angle="degree"/><worldbody><body><body name="object">'+''.join(parts)+'<body name="tray" pos="0 0 .106">'+''.join(b)+'</body></body><site name="bottom_site" pos="0 0 0" size=".001"/><site name="top_site" pos="0 0 .14" size=".001"/><site name="horizontal_radius_site" pos=".1 .1 0" size=".001"/></body></worldbody></mujoco>'

def wedge_xml():
 # Ramp descends toward the leading +x edge; the rear plateau supports the board.
 vertices=[(x,y,z) for y in (-.024,.024) for x,z in [(-.04,.006),(.09,.006),(.09,.012),(0,.10),(-.04,.10)]]
 v=' '.join(_fmt(p) for p in vertices)
 root=_wrap('relay_wedge','<geom name="base" type="box" pos=".025 0 .003" size=".065 .024 .003" mass=".03" friction=".6 .005 .0001" rgba=".7 .5 .1 1" group="0"/>'
  '<geom name="wedge_hull" type="mesh" mesh="ramp" mass=".15" friction=".3 .005 .0001" rgba=".85 .65 .12 1" group="0"/>'
  '<geom name="handle" type="box" pos="-.09 0 .04" size=".06 .008 .008" mass=".02" friction="1 .005 .0001" rgba=".3 .3 .32 1" group="0"/>'
  '<geom name="stem" type="box" pos="-.14 0 .074" size=".008 .008 .034" mass=".005" rgba=".3 .3 .32 1" group="0"/>'
  '<geom name="knob" type="box" pos="-.14 0 .112" size=".012 .012 .012" mass=".01" friction="2 .10 .01" condim="6" priority="2" rgba=".2 .2 .22 1" group="0"/>',.05,.17)
 return root.replace('<worldbody>',f'<asset><mesh name="ramp" vertex="{v}"/></asset><worldbody>')

class RelaySkills(Skills):
 def __init__(self,env,task,recorder=None):
  super().__init__(env,bias=task.inst['bias'],recorder=recorder);self.task=task;self.correction=np.zeros(3)
 def move_to(self,target,*a,**kw):
  r=super().move_to(np.array(target)-self.correction,*a,**kw);r['pos']=np.round(self.eef_pos()-self.bias,4).tolist();return r
 def reported_eef_pos(self):return self.eef_pos()-self.bias
 def _act(self,dpos,drot,grip):super()._act(dpos,drot,grip);self.task.monitor_step()

@register_task
class ShimRelay(LFFTask):
 name='lh_shim_relay';level='L2';category='state_restoration';failure_causes=('L1','L4','L2');failure_types=failure_causes
 protocol='cross';max_attempts=5;agent_max_steps=500
 instruction=('Put the red parcel on the right tray and the blue parcel on the left tray. There is one handled '
              'support wedge available for the two trays. Finish with both parcels resting entirely on their '
              'trays, the wedge returned to its yellow parking area, and the gripper open and clear. Each tray '
              'has a shallow retaining pocket and guide rails underneath.')
 instruction_indirect=('Deliver the warm-colored parcel to the robot’s right tray and the cool-colored parcel to its left tray. Leave both released and stable, return the single handled support to the marked parking area, and finish with the gripper open and clear.');capabilities=('Perceive','Reason','Plan','Restore')
 def make_bddl(self):
  objs=[]
  for n,c in enumerate(CARGO):
   cat=register_generated('LffRelayCargo'+('Red' if n==0 else 'Blue'),box_xml('relay_cargo'+str(n),(H,H,.022),(.8,.15,.12,1) if n==0 else (.12,.3,.85,1),friction=(.07,.005,.0001)))
   objs.append((c,cat,'cargo'+str(n),(-.35+n*.20,.02,-.34+n*.20,.03)))
  w=register_generated('LffRelayWedge',visible(wedge_xml()));objs.append((WEDGE,w,'wedge',(-.26,.31,-.25,.32)))
  fx=[]
  for n in range(2):
   cat=register_generated('LffRelayPlatform'+('Right' if n==0 else 'Left'),visible(platform_xml('relay'+str(n))),free=False)
   fx.append(('platform_'+str(n+1),cat,'platform'+str(n),(.15+n*.18,-.35,.16+n*.18,-.34)))
  mark=register_generated('LffRelayParking',_wrap('parking','<geom type="box" size=".16 .045 .0005" rgba=".90 .75 .20 .45" contype="0" conaffinity="0" mass="0" group="1"/>',.0005,.17),free=False)
  fx.append(('parking_1',mark,'parking',(.2,.1,.21,.11)))
  return write_bddl(self.name,self.instruction,objs,fx)
 def __init__(self,cam_res=None):
  super().__init__(cam_res);m=self.env.sim.model
  self.pb=[m.body_name2id(self.env.fixtures_dict['platform_'+str(n+1)].root_body) for n in range(2)]
  self.j=[m.joint_name2id('platform_'+str(n+1)+'_hinge') for n in range(2)]
  self.qa=[int(m.jnt_qposadr[j]) for j in self.j];self.tb=[int(m.jnt_bodyid[j]) for j in self.j]
  self.platform_geoms={k for k in range(m.ngeom) if (m.geom_id2name(k) or '').startswith('platform_')};self.wedge_geoms=set(envs.obj_geom_ids(self.env,WEDGE))
 def sample_instance(self,seed):
  rng=np.random.default_rng(seed);bias=[0,float(rng.choice([-1,1]))*.055,0]
  return dict(seed=seed,bias=bias,platforms=[[-.02,-.29],[-.02,.29]],park=[-.24,0],starts=[[-.30+float(rng.uniform(-.012,.012)),y+float(rng.uniform(-.012,.012)),.923] for y in (.13,-.13)])
 def apply_instance(self,i):
  self.inst=i;m,d=self.env.sim.model,self.env.sim.data
  for n,b in enumerate(self.pb):m.body_pos[b]=[*i['platforms'][n],.9];m.body_quat[b]=[1,0,0,0] if n==0 else [0,0,0,1];d.qpos[self.qa[n]]=0;m.jnt_range[self.j[n]]=np.radians([0,18])
  envs.set_obj_pose(self.env,WEDGE,[*i['park'],.901]);envs.scale_mass(self.env,WEDGE,.12)
  for n,c in enumerate(CARGO):envs.set_obj_pose(self.env,c,i['starts'][n])
  m.body_pos[m.body_name2id(self.env.fixtures_dict['parking_1'].root_body)]=[i['park'][0]-.03,i['park'][1],.9007]
 def reset_instance(self,i,recorder=None):
  np.random.seed(i['seed']);self.mon=None;self.env.reset();self.apply_instance(i);self.env.sim.forward();envs.settle(self.env,80)
  self.sk=RelaySkills(self.env,self,recorder);self.trace=[];self.phase_hook=None;self.traps={k:False for k in self.failure_causes};self.recovered=self.traps.copy();self.mon=dict(red_ever=False,red_lost=False);self.probing=False;self.obstacle_hits=0;self.last_insert=None;return self.sk
 def board_point(self,n,local):
  d=self.env.sim.data;return d.body_xpos[self.tb[n]]+d.body_xmat[self.tb[n]].reshape(3,3)@np.array(local)
 def cargo_ok(self,n):
  d=self.env.sim.data;p=envs.obj_pos(self.env,CARGO[n]);R=d.body_xmat[self.tb[n]].reshape(3,3);O=d.body_xmat[envs.body_id(self.env,CARGO[n])].reshape(3,3)
  points=np.array([R.T@(p+O@np.array([a*H,b*H,c*.022])-d.body_xpos[self.tb[n]]) for a in (-1,1) for b in (-1,1) for c in (-1,1)])
  return bool(np.all(np.abs(points[:,0])<.076) and np.all((points[:,1]>.004)&(points[:,1]<.156)) and .002<points[:,2].min()<.012 and not self.sk.holding(CARGO[n]))
 def monitor_step(self):
  if self.mon is None:return
  if self.probing:
   for c in self.env.sim.data.contact:
    if (c.geom1 in self.wedge_geoms and c.geom2 in self.platform_geoms) or (c.geom2 in self.wedge_geoms and c.geom1 in self.platform_geoms):self.obstacle_hits+=1
  ok=self.cargo_ok(0)
  if ok:self.mon['red_ever']=True
  elif self.mon['red_ever'] and not self.sk.holding(CARGO[0]):self.mon['red_lost']=True
 def label(self,text):
  r=dict(text=text,step=self.sk.n_steps,tray_degrees=[float(np.degrees(self.env.sim.data.qpos[q])) for q in self.qa],cargo=[self.cargo_ok(n) for n in range(2)],wedge_xyz=envs.obj_pos(self.env,WEDGE).tolist(),eef=safe_list(self.sk.eef_pos()),wedge_R=self.env.sim.data.body_xmat[envs.body_id(self.env,WEDGE)].round(3).tolist(),holding=self.sk.holding(WEDGE),parcels=[envs.obj_pos(self.env,c).tolist() for c in CARGO],insertion=self.last_insert);self.trace.append(r)
  if self.phase_hook:self.phase_hook(text,r)
 def knob(self):return self.env.sim.data.geom_xpos[self.env.sim.model.geom_name2id('wedge_1_knob')].copy()
 def pick_wedge(self):
  s=self.sk;k=self.knob();s.set_gripper(False,8);R=self.env.sim.data.body_xmat[envs.body_id(self.env,WEDGE)].reshape(3,3);s.move_to([*k[:2],1.20],yaw=float(np.arctan2(R[1,0],R[0,0])));s.move_to(k,speed=.08);s.set_gripper(True,20);s.move_to([*k[:2],1.20],speed=.08);s.hold(50);self.label('Wedge pickup check');return bool(s.holding(WEDGE))
 def park_wedge(self):
  s=self.sk;off=envs.obj_pos(self.env,WEDGE)-s.eef_pos();goal=np.array([*self.inst['park'],.902])-off
  s.move_to([*goal[:2],1.20]);s.move_to(goal,speed=.08);s.set_gripper(False,10);s.move_to([*goal[:2],1.22]);s.hold(60)
 def align_wedge(self):
  s=self.sk
  for _ in range(2):
   R=self.env.sim.data.body_xmat[envs.body_id(self.env,WEDGE)].reshape(3,3);angle=float(np.arctan2(R[1,0],R[0,0]));yaw=s.yaw-angle
   s.move_to([*s.eef_pos()[:2],1.22],yaw=yaw);s.hold(40)
 def insert(self,n,wrong=False):
  s=self.sk;sign=1 if n==0 else -1;center=np.array([-.04,self.inst['platforms'][n][1]+sign*.11,.902]);yaw=0
  self.align_wedge()
  if wrong:
   yaw=s.yaw+np.pi/2;s.move_to([*s.eef_pos()[:2],1.22],yaw=yaw);s.hold(40)
  yaw=s.yaw;self.label('Wedge orientation ready');off=envs.obj_pos(self.env,WEDGE)-s.eef_pos()
  start=center.copy();start[0]=-.20;goal=start-off
  s.move_to([*goal[:2],1.22],yaw=yaw);s.move_to(goal,yaw=yaw,speed=.06);self.label('Wedge insertion start')
  target=center-off;self.probing=wrong;self.obstacle_hits=0;s.move_to(target,yaw=yaw,speed=.025,max_steps=260);self.probing=False
  err=float(np.linalg.norm(envs.obj_pos(self.env,WEDGE)[:2]-center[:2]));self.last_insert=dict(wrong=wrong,object_error=err,obstacle_contacts=self.obstacle_hits,blocked=bool(err>.03 and self.obstacle_hits>0));self.label('Wedge insertion contact')
  if wrong:
   s.move_to(goal,yaw=yaw,speed=.04);s.move_to([*goal[:2],1.22]);s.hold(20)
  else:
   s.set_gripper(False,10);s.move_to([*s.eef_pos()[:2],1.22]);s.hold(100)
 def extract(self,n):
  s=self.sk;k=self.knob();s.set_gripper(False,8);s.move_to([*k[:2],1.22],yaw=0);s.move_to(k,speed=.06);s.set_gripper(True,20)
  s.move_to([k[0]-.20,k[1],k[2]],speed=.03);s.move_to([k[0]-.20,k[1],1.22],speed=.08);s.hold(100)
 def pick_cargo(self,n):
  s=self.sk;p=envs.obj_pos(self.env,CARGO[n]);s.set_gripper(False,8);s.move_to([*p[:2],1.23],yaw=0);s.move_to(p,speed=.08);s.set_gripper(True,20);s.move_to([*p[:2],1.23],speed=.08);self.label('Parcel pickup check '+str(n));return bool(s.holding(CARGO[n]))
 def put_cargo(self,n,pocket):
  s=self.sk;local=[.030,.07,.027] if pocket else [-.04,.11,.027];goal=self.board_point(n,local)
  off=envs.obj_pos(self.env,CARGO[n])-s.eef_pos();goal-=off
  s.move_to([*goal[:2],1.23]);s.move_to(goal,speed=.06);s.set_gripper(False,10);s.move_to([*goal[:2],1.24]);s.hold(80)
 def execute(self,i,p):
  mode=p.get('mode','adaptive');s=self.sk
  if mode=='blind':s.correction=np.array(p.get('jitter',[0,0,0]))
  self.label('Two trays, one shared support wedge')
  if mode=='oracle':s.correction=s.bias.copy()
  else:
   k=self.knob();q=np.array([*k[:2],1.20]);s.move_to(q);obs=(s.eef_pos()-q)*[1,1,0]
   ok=self.pick_wedge();self.traps['L1']=not ok;self.label('L1: support-wedge grasp missed')
   if mode in ('naive','blind'):
    if not ok:return
   else:s.correction=obs
  if not self.pick_wedge():self.label('Wedge pickup failed');return
  self.recovered['L1']=True
  if mode!='oracle':
   self.insert(0,True);self.traps['L4']=self.last_insert['blocked'];self.label('L4: sideways wedge blocked at the support slot')
   if mode in ('naive','blind'):return
   if not s.holding(WEDGE):self.label('Wrong-orientation recovery lost wedge');return
   self.align_wedge();self.park_wedge();self.label('Regrasp the wedge after contact shifted it in the fingers')
   if not self.pick_wedge():return
  self.insert(0);self.recovered['L4']=bool(abs(np.degrees(self.env.sim.data.qpos[self.qa[0]]))<5);self.label('Aligned wedge insertion check')
  if not self.recovered['L4']:return
  if not self.pick_cargo(0):return
  self.put_cargo(0,mode=='oracle');self.label('First parcel placed')
  if not self.cargo_ok(0):return
  self.extract(0);self.traps['L2']=not self.cargo_ok(0);self.label('L2: reclaiming support lost the first placement')
  self.insert(1);self.label('Shared wedge transferred to the second tray')
  if not self.pick_cargo(1):return
  self.put_cargo(1,True)
  if not self.cargo_ok(0):
   if not self.pick_cargo(0):self.label('Fallen parcel pickup failed');return
   off=envs.obj_pos(self.env,CARGO[0])-s.eef_pos();goal=np.array([-.30,.13,.925])-off
   s.move_to([*goal[:2],1.23]);s.move_to(goal,speed=.08);s.set_gripper(False,10);s.move_to([*goal[:2],1.23]);s.hold(30);self.label('Park the fallen parcel before raising its tray')
   self.extract(1);self.insert(0)
   if not self.pick_cargo(0):return
   self.put_cargo(0,True);self.label('Restore first parcel inside the retaining pocket')
   self.extract(0)
  else:self.extract(1)
  self.park_wedge();self.recovered['L2']=self.cargo_ok(0);s.set_gripper(False,8);s.move_to([-.40,0,1.25]);s.hold(50);self.label('Both parcels retained after support returned')
 def outcome(self,i):
  self.sk.hold(100);p=envs.obj_pos(self.env,WEDGE);v=dict(red=self.cargo_ok(0),blue=self.cargo_ok(1),wedge_parked=bool(np.linalg.norm(p[:2]-i['park'])<.020 and .895<p[2]<.910 and self.env.sim.data.body_xmat[envs.body_id(self.env,WEDGE)].reshape(3,3)[2,2]>.98),gripper_open=bool(self.sk.grip<0),gripper_clear=bool(self.sk.eef_pos()[2]>1.13))
  static=all(np.linalg.norm(self.env.sim.data.qvel[envs.free_joint_addr(self.env,c)[1]:envs.free_joint_addr(self.env,c)[1]+6])<.04 for c in (*CARGO,WEDGE))
  return dict(success=bool(all(v.values()) and static),stages=v,static=bool(static),traps=self.traps.copy(),recovered=self.recovered.copy(),detail=str(v))
 def default_params(self,i):return {'mode':'naive'}
 def oracle_params(self,i):return {'mode':'oracle'}
 def adapt_params(self,i,h):return {'mode':'adaptive'}
 def run_scripted(self,kind,inst,k=None,seed=0,on_attempt=None):
  hist=[]
  for n in range((k or 5) if kind=='blind' else 1):
   self.reset_instance(inst);p={'mode':kind}
   if kind=='blind':p['jitter']=(np.random.default_rng(seed+n).uniform(-.008,.008,3)*[1,1,0]).tolist()
   self.execute(inst,p);o=self.outcome(inst);hist.append(dict(attempt=n+1,params=p,outcome=o))
   if on_attempt:on_attempt(n+1,self.env,o)
   if o['success']:break
  return hist
