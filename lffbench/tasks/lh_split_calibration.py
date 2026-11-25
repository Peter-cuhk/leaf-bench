"""Two-workstation packing: calibration transfer, collateral damage, geometric fit.

A repeatable command-coordinate calibration varies with workstation (sign of y),
not with phase or policy. No object poses are written after reset. Learning a
far-workstation correction and blindly reusing it at the near destination can
undo the earlier placement. A long module must also be aligned with its tray.
"""
import numpy as np
import xml.etree.ElementTree as ET
from .. import envs
from ..bddl import write_bddl
from ..objects import box_xml,bin_xml,register_generated
from ..skills import Skills
from ..task_base import LFFTask,register_task
from .lh_shelf_droop import jar_xml,JAR_H,KNOB_Z
from .lh_lid_box import mark_xml

RED='module_red_1';BLUE='module_blue_1';HALF=np.array([.045,.012,.012])
class SplitSkills(Skills):
 def __init__(self,env,task,recorder=None):
  super().__init__(env,recorder=recorder);self.task=task;self.correction=np.zeros(3)
 def move_to(self,target,*a,**kw):
  q=np.array(target)-self.correction
  self.bias=np.array(self.task.inst['far_bias'] if q[1]>.04 else self.task.inst['near_bias'])
  rep=super().move_to(q,*a,**kw);rep['pos']=np.round(self.reported_eef_pos(),4).tolist();return rep
 def reported_eef_pos(self):return self.eef_pos()-self.bias
 def _act(self,dpos,drot,grip):
  super()._act(dpos,drot,grip);self.task.monitor_step()

@register_task
class SplitCalibration(LFFTask):
 name='lh_split_calibration';level='L1';category='system_identification';failure_causes=('L1','L2','L4');failure_types=failure_causes
 protocol='cross';max_attempts=5;agent_max_steps=240
 instruction=('Prepare the two modules for handover: stand the red module on its red square, and fit the entire '
              'long blue module inside the narrow tray. Leave both released and stable, with the gripper open '
              'and clear. The red module has a graspable top knob. The work areas are on opposite sides of the desk.')
 instruction_indirect=('Stand the tall module with the round top on its matching square, and fit the entire elongated module inside the narrow open tray. Leave both released and stable, with the gripper open and clear.');capabilities=('Perceive','Reason','Plan','Restore')
 def make_bddl(self):
  rr=ET.fromstring(jar_xml('split_red',(.8,.15,.1,1)))
  for g in rr.findall('.//geom'):
   if g.get('type')=='box':
    sz=np.fromstring(g.get('size'),sep=' ');sz[:2]*=.6;g.set('size',' '.join(map(str,sz)))
  r=register_generated('LffSplitRed',ET.tostring(rr,encoding='unicode'))
  b=register_generated('LffSplitBlue',box_xml('split_blue',HALF,(.1,.3,.85,1),density=1000))
  tray=register_generated('LffSplitTray',bin_xml('split_tray',(.051,.019),.022),free=False)
  mark=register_generated('LffSplitMark',mark_xml('split_mark',(.8,.1,.1,1)),free=False)
  return write_bddl(self.name,self.instruction,[(RED,r,'red_region',(-.36,-.16,-.35,-.15)),(BLUE,b,'blue_region',(-.17,.23,-.16,.24))],
                    [('tray_1',tray,'tray_region',(.2,-.3,.21,-.29)),('mark_1',mark,'mark_region',(.2,.3,.21,.31))])
 def sample_instance(self,seed):
  rng=np.random.default_rng(seed);v=float(rng.uniform(.053,.057))
  return dict(seed=seed,near_bias=[0,-v,0],far_bias=[0,v,0],red_xy=[-.35,-.12],blue_xy=[-.16,.24],red_goal=[-.22,-.24],blue_goal=[-.21,-.13])
 def apply_instance(self,i):
  self.inst=i;m=self.env.sim.model
  envs.set_obj_pose(self.env,RED,[*i['red_xy'],envs.TABLE_Z+JAR_H/2+.001]);envs.scale_mass(self.env,RED,.08)
  envs.set_obj_pose(self.env,BLUE,[*i['blue_xy'],envs.TABLE_Z+HALF[2]+.001],yaw=np.pi/2)
  for name,xy,z in [('tray_1',i['blue_goal'],.914),('mark_1',i['red_goal'],.901)]:
   m.body_pos[m.body_name2id(self.env.fixtures_dict[name].root_body)]=[*xy,z]
 def reset_instance(self,i,recorder=None):
  np.random.seed(i['seed']);self.mon=None;self.env.reset();self.apply_instance(i);self.env.sim.forward();envs.settle(self.env,10)
  self.sk=SplitSkills(self.env,self,recorder);self.trace=[];self.phase_hook=None;self.traps={k:False for k in self.failure_causes};self.recovered=self.traps.copy()
  self.mon=dict(red_ever=False,red_lost=False,red_restored=False);return self.sk
 def red_ok(self):
  p=envs.obj_pos(self.env,RED);R=self.env.sim.data.body_xmat[envs.body_id(self.env,RED)].reshape(3,3)
  return bool(np.linalg.norm(p[:2]-self.inst['red_goal'])<.022 and R[2,2]>.96 and abs(p[2]-(.9+JAR_H/2))<.008 and not self.sk.holding(RED))
 def blue_ok(self):
  p=envs.obj_pos(self.env,BLUE);R=self.env.sim.data.body_xmat[envs.body_id(self.env,BLUE)].reshape(3,3)
  corners=np.array([p+R@(HALF*[a,b,c]) for a in (-1,1) for b in (-1,1) for c in (-1,1)])
  return bool(np.all(np.abs(corners[:,:2]-self.inst['blue_goal'])<[.052,.020]) and corners[:,2].max()<.936 and corners[:,2].min()>.903 and not self.sk.holding(BLUE))
 def monitor_step(self):
  if self.mon is None:return
  ok=self.red_ok()
  if ok:
   if self.mon['red_lost']:self.mon['red_restored']=True
   self.mon['red_ever']=True
  elif self.mon['red_ever'] and not self.sk.holding(RED):self.mon['red_lost']=True
 def label(self,text):
  r=dict(text=text,step=self.sk.n_steps,red_ok=self.red_ok(),blue_ok=self.blue_ok(),red_xyz=envs.obj_pos(self.env,RED).tolist(),blue_xyz=envs.obj_pos(self.env,BLUE).tolist());self.trace.append(r)
  if self.phase_hook:self.phase_hook(text,r)
 def observe_offset(self,xy):
  s=self.sk;q=np.array([*xy,1.18]);s.move_to(q);return (s.eef_pos()-q+s.correction)*[1,1,0]
 def pick(self,name,yaw=None):
  s=self.sk;p=envs.obj_pos(self.env,name);R=self.env.sim.data.body_xmat[envs.body_id(self.env,name)].reshape(3,3)
  if name==RED:
   goal=p+R@np.array([0,0,KNOB_Z-JAR_H/2]);yaw=float(np.arctan2(R[1,2],R[0,2])) if R[2,2]<.7 else 0
  else:
   goal=p.copy();yaw=float(np.arctan2(R[1,0],R[0,0])) if yaw is None else yaw
  s.set_gripper(False,8);s.move_to([*goal[:2],1.20],yaw=yaw);s.move_to(goal,yaw=yaw,speed=.08,max_steps=150);s.set_gripper(True,20)
  s.move_to([*goal[:2],1.20],speed=.1);s.hold(20);return bool(s.holding(name))
 def place(self,name,xy,z,yaw):
  s=self.sk;off=envs.obj_pos(self.env,name)-s.eef_pos();s.move_to([*s.eef_pos()[:2],1.20],yaw=yaw)
  # Update the held offset after rotating the module.
  off=envs.obj_pos(self.env,name)-s.eef_pos();goal=np.array([*xy,z])-off
  s.move_to([*goal[:2],1.20],yaw=yaw);s.move_to(goal,yaw=yaw,speed=.08,max_steps=160)
  s.set_gripper(False,12);s.move_to([*goal[:2],1.23]);s.hold(40)
 def execute(self,i,p):
  mode=p.get('mode','adaptive');s=self.sk
  if mode=='blind':s.correction=np.array(p.get('jitter',[0,0,0]))
  self.label('Two workstations: preserve earlier placements')
  if mode=='oracle':near=np.array(i['near_bias'])
  else:
   near=self.observe_offset(i['red_xy']);ok=self.pick(RED);self.traps['L1']=not ok;self.label('L1: near-workstation grasp missed')
   if mode in ('naive','blind') and not ok:return
  if mode not in ('naive','blind'):s.correction=near
  if not self.pick(RED):self.label('Red pickup failed');return
  self.recovered['L1']=True;self.place(RED,i['red_goal'],.9+JAR_H/2+.003,0);self.label('Red module placed correctly')
  if mode=='oracle':far=np.array(i['far_bias'])
  else:
   ok=self.pick(BLUE);self.label('L1 transfer: near correction fails at the far workstation')
   if mode in ('naive','blind'):
    if not ok:return
    self.place(BLUE,i['blue_goal'],.922,np.pi/2);return
   far=self.observe_offset(i['blue_xy'])
  s.correction=far
  if not self.pick(BLUE):self.label('Far pickup failed');return
  if mode!='oracle':
   self.place(BLUE,i['blue_goal'],.922,np.pi/2);self.traps['L2']=bool(not self.red_ok());self.label('L2: reusing far correction disturbed the red module')
   s.correction=near
   if not self.pick(RED):self.label('Red restoration pickup failed');return
   self.place(RED,[-.40,-.28],.9+JAR_H/2+.003,0);self.label('Clear the disturbed red module before recovering the blue module')
   if not self.pick(BLUE):self.label('Blue recovery pickup failed');return
   self.place(BLUE,i['blue_goal'],.922,np.pi/2);self.traps['L4']=not self.blue_ok();self.label('L4: the long module bridges the narrow tray')
   if not self.pick(RED):return
   self.place(RED,i['red_goal'],.9+JAR_H/2+.003,0);self.recovered['L2']=self.red_ok();self.label('L2 recovery: restored red using the near-workstation correction')
   if not self.pick(BLUE):self.label('Blue alignment pickup failed');return
  s.correction=near;self.place(BLUE,i['blue_goal'],.920,0);self.recovered['L4']=self.blue_ok();self.label('Aligned module fits; recheck both completed placements')
  if not self.red_ok():
   if self.pick(RED):self.place(RED,i['red_goal'],.9+JAR_H/2+.003,0)
  s.set_gripper(False,8);s.move_to([-.40,-.05,1.25]);s.hold(30)
 def outcome(self,i):
  self.sk.hold(100);stages=dict(red_on_mark=self.red_ok(),blue_in_tray=self.blue_ok(),gripper_open=bool(self.sk.grip<0),gripper_clear=bool(self.sk.eef_pos()[2]>1.13))
  static=all(np.linalg.norm(self.env.sim.data.qvel[envs.free_joint_addr(self.env,n)[1]:envs.free_joint_addr(self.env,n)[1]+6])<.06 for n in (RED,BLUE))
  return dict(success=bool(all(stages.values()) and static),stages=stages,static=bool(static),traps=self.traps.copy(),recovered=self.recovered.copy(),detail=str(stages))
 def default_params(self,i):return {'mode':'naive'}
 def oracle_params(self,i):return {'mode':'oracle'}
 def adapt_params(self,i,h):return {'mode':'adaptive'}
 def run_scripted(self,kind,inst,k=None,seed=0,on_attempt=None):
  hist=[]
  for n in range((k or 5) if kind=='blind' else 1):
   self.reset_instance(inst);params={'mode':kind};self.execute(inst,params);o=self.outcome(inst);hist.append(dict(attempt=n+1,params=params,outcome=o))
   if on_attempt:on_attempt(n+1,self.env,o)
   if o['success']:break
  return hist
