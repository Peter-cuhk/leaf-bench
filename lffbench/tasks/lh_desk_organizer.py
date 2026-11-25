"""Clear a desk: calibration, extract a supporting book, restore lost tray contents.

Continuous joint spring and ordinary contacts only. Object pose writes occur at
reset. The book is a real support: extracting it changes the load path. Existing
mug/book meshes are resized to the specified collision dimensions.
"""
import copy
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import libero.libero as libero_pkg
from .. import envs
from ..bddl import write_bddl
from ..objects import register_generated, bin_xml, _fmt
from ..task_base import register_task
from .lh_shelf_droop import (ShelfDroop,DroopSkills,jar_xml,shelf_xml,COLOURS,JARS,
    GLASS_RGBA,SHELF,SHELF_MODEL,BOARD_MASS,BOARD_D,GAP,G,JAR_H,KNOB_Z,BOARD_TOP,BOARD_T)

ASSETS=Path(libero_pkg.__file__).parent/'assets'

def textured_visual(rel,half,centre):
    root=ET.parse(ASSETS/rel).getroot();asset=copy.deepcopy(root.find('asset'))
    source=(ASSETS/rel).parent
    for el in asset:
        if el.get('file'):el.set('file',str((source/el.get('file')).resolve()))
    mesh=asset.find('mesh');data=Path(mesh.get('file')).read_bytes()
    nv=int(np.frombuffer(data[:4],dtype='<i4')[0]);v=np.frombuffer(data,dtype='<f4',offset=16,count=nv*3).reshape(-1,3)
    lo,hi=v.min(0),v.max(0);scale=2*np.array(half)/(hi-lo)
    mesh.set('scale',_fmt(scale))
    geom=copy.deepcopy(root.find('.//geom'));geom.attrib.pop('density',None)
    geom.set('mass','0');geom.set('quat','1 0 0 0');geom.set('pos',_fmt(np.array(centre)-(lo+hi)*scale/2))
    geom.set('contype','0');geom.set('conaffinity','0');geom.set('group','1')
    return asset,geom

def desk_item(c):
    root=ET.fromstring(jar_xml('lff_lhs_jar_'+c,GLASS_RGBA[c]));body=root.find('worldbody/body/body')
    if c=='green':
        # Upright book: flat top supports the underside of the tray, narrow enough to grasp after extraction.
        for g in list(body.findall('geom')):body.remove(g)
        body.append(ET.fromstring('<geom name="lff_lhs_jar_green_body" type="box" pos="0 0 -0.001" size=".030 .014 .050" friction=".15 .005 .0001" priority="2" group="0"/>'))
        body.append(ET.fromstring('<geom name="lff_lhs_jar_green_knob" type="box" pos="-.075 0 .075" size=".012 .012 .012" friction="2 .05 .001" condim="6" priority="2" group="0"/>'))
        body.append(ET.fromstring('<geom type="box" pos="-.050 0 .020" size=".025 .008 .006" friction="1 .005 .0001" group="0"/>'))
        body.append(ET.fromstring('<geom type="box" pos="-.075 0 .0475" size=".006 .006 .0275" friction="1 .005 .0001" group="0"/>'))
        for pos,size in [('-.075 0 .075','.012 .012 .012'),('-.075 0 .0475','.006 .006 .0275'),('-.050 0 .020','.025 .008 .006')]:
            body.append(ET.fromstring(f'<geom type="box" pos="{pos}" size="{size}" rgba=".48 .50 .54 1" mass="0" contype="0" conaffinity="0" group="1"/>'))
        a,g=textured_visual('turbosquid_objects/black_book/black_book.xml',(.030,.014,.050),(0,0,-.001));root.insert(0,a);body.append(g)
    elif c=='blue':
        # A mug with a graspable lid; retain the verified knob/neck and collision hull.
        for g in list(body.findall('geom')):
            if g.get('group')=='1' and g.get('type')=='box':body.remove(g)
        a,g=textured_visual('turbosquid_objects/porcelain_mug/porcelain_mug.xml',(.030,.030,.030),(0,0,-JAR_H/2+.030));root.insert(0,a);body.append(g)
    return ET.tostring(root,encoding='unicode')

class DeskSkills(DroopSkills):
    def __init__(self,env,task,recorder=None):
        super().__init__(env,task,recorder);self.bias=np.array(task.inst['bias']);self.correction=np.zeros(3)
    def reported_eef_pos(self):return self.eef_pos()-self.bias
    def move_to(self,target,*a,**kw):
        r=super().move_to(np.array(target)-self.correction,*a,**kw);r['pos']=np.round(self.reported_eef_pos(),4).tolist();return r

@register_task
class DeskOrganizer(ShelfDroop):
    name='lh_desk_organizer';level='L2';category='state_restoration'
    failure_causes=('L1','L3','L2');failure_types=failure_causes;agent_max_steps=360
    instruction=('Clear the desk: place the red paperweight, the lidded mug and the yellow supply jar upright '
                 'on the side tray, and put the black book into the organizer bin. Leave the book fully clear '
                 'of the tray, all items stable, and the gripper open and clear. The mug and small jars have '
                 'graspable lid knobs. The book has a side pull tab. The book must end in the organizer, not underneath the tray.')
    instruction_indirect=('Put the desk weight, handled cup and small stationery container upright on the raised side tray. Store the slim dark book in the open organizer. Leave all items released and stable, with the gripper open and clear.')
    agent_object_names=['red paperweight','lidded mug','yellow supply jar','black book','side tray','organizer bin']
    def make_bddl(self):
        objs=[]
        for n,(c,j) in enumerate(zip(COLOURS,JARS)):
            cat=register_generated('LffDeskItem'+c.capitalize(),desk_item(c))
            objs.append((j,cat,c+'_region',(-.30+n*.12,.30,-.29+n*.12,.31)))
        sh=register_generated('LffDeskTray',shelf_xml(SHELF_MODEL),free=False)
        bn=register_generated('LffDeskBin',bin_xml('desk_bin',(.110,.110),.022),free=False)
        return write_bddl(self.name,self.instruction,objs,[(SHELF,sh,'tray_region',(.2,-.31,.21,-.30)),('bin_1',bn,'bin_region',(-.43,-.35,-.42,-.34))])
    def sample_instance(self,seed):
        i=super().sample_instance(seed);rng=np.random.default_rng(seed)
        i.update(side='right',wall_y=-.26,shelf_x=-.15,stiffness=2.5,damping=.45,
                 bias=[0,float(rng.choice([-1,1]))*.065,0],bin_xy=[-.30,.25])
        i['mass'].update(red=.60,blue=.08,green=.15,yellow=.06)
        i['mu'].update(red=.8,blue=.18,green=.15,yellow=.25)
        i['start'].update(red=[-.32,.02],blue=[-.12,.18],green=[-.33,-.10],yellow=[float(rng.uniform(.025,.055)),float(rng.uniform(.165,.195))])
        i['yaw0']={c:0. for c in COLOURS};return i
    def apply_instance(self,i):
        super().apply_instance(i);m=self.env.sim.model
        m.qpos_spring[self.qa]=-BOARD_MASS*G*(BOARD_D/2+GAP)/i['stiffness']
        m.body_pos[m.body_name2id(self.env.fixtures_dict['bin_1'].root_body)]=[*i['bin_xy'],envs.TABLE_Z+.014]
        # Generated symmetric jars tolerate LIBERO's canonical 180-degree yaw; the asymmetric pull tab does not.
        envs.set_obj_pose(self.env,JARS[1],[*i['start']['green'],envs.TABLE_Z+.0515],yaw=0)
        self.env.sim.data.qfrc_applied[self.da]=0
    def _bracket(self):self.env.sim.data.qfrc_applied[self.da]=0
    def reset_instance(self,i,recorder=None):
        np.random.seed(int(i['seed']));super().reset_instance(i)
        self.sk=DeskSkills(self.env,self,recorder);self.trace=[];self.phase_hook=None
        self.traps={k:False for k in self.failure_causes};self.recovered=self.traps.copy();return self.sk
    def label(self,text):
        r=dict(text=text,step=self.sk.n_steps,tray_deg=float(np.degrees(self.angle())),mug_on_tray=bool(self.on_board(2)),book_xy=envs.obj_pos(self.env,JARS[1])[:2].tolist(),book_held=self.held(JARS[1]))
        self.trace.append(r)
        if self.phase_hook:self.phase_hook(text,r)
    def book_corners(self):
        p=envs.obj_pos(self.env,JARS[1]);R=self.env.sim.data.body_xmat[envs.body_id(self.env,JARS[1])].reshape(3,3)
        return np.array([p+R@(np.array(center)+np.array(half)*[a,b,c]) for center,half in [((0,0,-.001),(.030,.014,.050)),((-.075,0,.075),(.012,.012,.012)),((-.075,0,.0475),(.006,.006,.0275)),((-.050,0,.020),(.025,.008,.006))] for a in (-1,1) for b in (-1,1) for c in (-1,1)])
    def top_book_probe(self):
        s=self.sk;p=envs.obj_pos(self.env,JARS[1]);g=p+np.array([0,0,.035])
        s.set_gripper(False,15);s.move_to([*g[:2],1.20],yaw=0);s.move_to(g,speed=.08);s.set_gripper(True,20);s.move_to([*g[:2],1.20],speed=.08)
        return self.held(JARS[1])
    def move_book_out(self):
        s=self.sk;k=self.knob_xyz(JARS[1]);s.set_gripper(False,15);s.move_to([*k[:2],1.20],yaw=0)
        s.move_to(k,speed=.08);s.set_gripper(True,20);self.label('Recovery: grasp the side pull tab')
        s.move_to([k[0],.055,k[2]],speed=.04);s.move_to([k[0],.055,1.18],speed=.08);s.hold(60);self.label('Book extraction check')
    def stow_book(self):
        if not self.held(JARS[1]):
            s=self.sk;k=self.knob_xyz(JARS[1]);R=self.env.sim.data.body_xmat[envs.body_id(self.env,JARS[1])].reshape(3,3);yaw=float(np.arctan2(R[1,0],R[0,0]))+np.pi/2
            s.set_gripper(False,15);s.move_to([*k[:2],1.18],yaw=yaw);s.move_to(k,speed=.08);s.set_gripper(True,20);s.move_to([*k[:2],1.18],speed=.08)
            if not self.held(JARS[1]):return False
        s=self.sk;xy=self.inst['bin_xy'];p=envs.obj_pos(self.env,JARS[1]);off=p-s.eef_pos()
        s.move_to([xy[0]-off[0],xy[1]-off[1],1.20]);s.hold(30)
        p=envs.obj_pos(self.env,JARS[1]);off=p-s.eef_pos();R=self.env.sim.data.body_xmat[envs.body_id(self.env,JARS[1])].reshape(3,3)
        low=self.book_corners()[:,2].min()-p[2]
        goal=np.array([*xy,.910-low])-off
        s.move_to([goal[0],goal[1],1.20]);s.move_to(goal,speed=.06);s.set_gripper(False,15);s.move_to([goal[0],goal[1],1.20]);s.hold(30);return True
    def execute(self,i,p):
        mode=p.get('mode','adaptive');s=self.sk
        if mode=='blind':s.correction=np.array(p.get('jitter',[0,0,0]))
        self.label('Clear desk: paperweight, mug, supplies and book')
        if mode=='oracle':s.correction=s.bias.copy()
        else:
            k=self.knob_xyz(JARS[0]);s.move_to([*k[:2],1.20]);observed=s.eef_pos()-np.array([*k[:2],1.20])
            ok=self.pick(JARS[0],tries=1,v=.15);self.traps['L1']=not ok;self.label('L1: paperweight grasp missed')
            if mode in ('naive','blind'):
                if not ok:return
            else:
                s.correction=observed*np.array([1,1,0]);self.recovered['L1']=self.pick(JARS[0],tries=2,v=.15)
                if not self.recovered['L1']:self.label('Paperweight recovery failed');return
                self.label('L1 recovered: compensated the observed offset')
        if mode=='oracle' and not self.pick(JARS[0]):return
        self.put(JARS[0],-.09,.14)
        if not self.pick(JARS[2]):return
        self.put(JARS[2],.055,.13);s.hold(80)
        self.label('Mug and paperweight organized; book still supports the tray')
        ok=self.top_book_probe();self.traps['L3']=not ok;self.label('L3: top grasp of the covered book failed')
        if mode in ('naive','blind') or ok:return
        self.move_book_out();self.recovered['L3']=bool(self.book_corners()[:,0].max()<i['shelf_x']-.202 or self.book_corners()[:,1].min()>i['wall_y']+GAP+BOARD_D+.002)
        if not self.recovered['L3']:self.label('Book extraction failed');return
        self.traps['L2']=not self.on_board(2);self.label('L2: removing the support lost the mug placement')
        if not self.stow_book():self.label('Book stow failed');return
        if not self.pick(JARS[0]):return
        self.put(JARS[0],-.09,.035)
        if not self.pick(JARS[2]):return
        self.put(JARS[2],.055,.06)
        if not self.pick(JARS[3]):return
        self.put(JARS[3],.13,.045)
        s.hold(120);self.recovered['L2']=self.on_board(2)
        self.label('Recovered: move weight toward hinge and restore mug')
        s.set_gripper(False,10);s.move_to([-.4,.08,1.25]);s.hold(20)
    def outcome(self,i):
        self.sk.hold(150);p=envs.obj_pos(self.env,JARS[1]);R=self.env.sim.data.body_xmat[envs.body_id(self.env,JARS[1])].reshape(3,3)
        corners=self.book_corners()
        book=bool(np.all(np.abs(corners[:,:2]-i['bin_xy'])<.111) and .902<corners[:,2].min()<.93 and not self.held(JARS[1]))
        vals={c:bool(self.on_board(n)) for n,c in [(0,'paperweight'),(2,'mug'),(3,'supplies')]}
        vals.update(book_stowed=book,gripper_open=bool(self.sk.grip<0),gripper_clear=bool(self.sk.eef_pos()[2]>1.13))
        static=all(np.linalg.norm(self.env.sim.data.qvel[self.jdof[j]:self.jdof[j]+6])<.06 for j in JARS)
        return dict(success=bool(all(vals.values()) and static),stages=vals,static=bool(static),tray_deg=float(np.degrees(self.angle())),traps=self.traps.copy(),recovered=self.recovered.copy(),detail='Tray objects: '+str(vals)+f'; tray angle {np.degrees(self.angle()):.1f} degrees.')
    def default_params(self,i):return {'mode':'naive'}
    def oracle_params(self,i):return {'mode':'oracle'}
    def adapt_params(self,i,h):return {'mode':'adaptive'}
    def run_scripted(self,kind,inst,k=None,seed=0,on_attempt=None):
        hist=[]
        for n in range((k or 5) if kind=='blind' else 1):
            self.reset_instance(inst);params={'mode':kind}
            if kind=='blind':params['jitter']=(np.random.default_rng(seed+n).uniform(-.008,.008,3)*[1,1,0]).tolist()
            self.execute(inst,params);out=self.outcome(inst)
            hist.append(dict(attempt=n+1,params=params,outcome=out))
            if on_attempt:on_attempt(n+1,self.env,out)
            if out['success']:break
        return hist
