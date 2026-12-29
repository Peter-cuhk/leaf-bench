"""Development composite: physically load two products and a card, then steer a weighted shipping tray.
L1 fixed calibration bias, L3 card edge strategy, L5 off-centre loaded push. Not in the main set.
"""
import numpy as np
import copy
import xml.etree.ElementTree as ET
from .. import envs
from ..bddl import write_bddl
from ..objects import box_xml, register_generated
from ..task_base import LFFTask, register_task
from .l3_card_edge import CardEdge, card_xml, BOARD_HALF, BOARD_TOP, CARD_HALF, GRASP_OUT
from .l7_offcenter_push import (OffcenterPush, PushSkills, long_box_xml, rect_frame_xml, HALF,
                               MASS, MU, box_fit, box_corners, _yaw, _rot)

PRODUCTS = ('product_red_1', 'product_blue_1')
CARGO = PRODUCTS + ('card_1',)
PH = .014


def shipping_xml():
    xml = long_box_xml('lff_dispatch_box')
    parts=[]
    for k,(p,h) in enumerate([((.042,0,.025),(.003,.11,.005)),((-.042,0,.025),(.003,.11,.005)),
                              ((0,.107,.032),(.039,.003,.012)),((0,-.107,.032),(.039,.003,.012))]):
        parts.append(f'<geom name="dispatch_wall{k}" type="box" pos="{p[0]} {p[1]} {p[2]}" size="{h[0]} {h[1]} {h[2]}" group="0" mass=".001" friction=".5 .005 .0001" rgba=".6 .4 .2 1"/>')
    return xml.replace('      </body>', '\n'.join(parts)+'\n      </body>',1)


class DispatchSkills(PushSkills):
    def __init__(self, env, task, bias, recorder=None):
        super().__init__(env,bias=bias,recorder=recorder,target=task.target_xy(task.inst))
        self.task=task
        self.closes=[]
        self.correction=np.zeros(3)
        self.n_commands=0
    def reported_eef_pos(self):
        return self.eef_pos()-self.bias
    def move_to(self,target,*args,**kwargs):
        self.n_commands+=1
        if self.n_commands>self.task.agent_max_steps:raise RuntimeError("dispatch command budget exceeded")
        rep=super().move_to(np.asarray(target)-self.correction,*args,**kwargs)
        rep['pos']=np.round(self.reported_eef_pos(),4).tolist()
        return rep
    def _act(self,dpos,drot,grip):
        super()._act(dpos,drot,grip)
        self.task.monitor_step()
        if self.n_steps*.05>=3*self.task.agent_max_steps:raise RuntimeError('dispatch simulation budget exceeded')
    def set_gripper(self,close,steps=15):
        self.n_commands+=1
        if self.n_commands>self.task.agent_max_steps:raise RuntimeError("dispatch command budget exceeded")
        ctx=self.task.close_context() if close and self.grip<0 else None
        rep=super().set_gripper(close,steps)
        if ctx is not None:
            ctx.update(held=self.holding('card_1'),width=round(self.gripper_width(),4))
            self.closes.append(ctx)
        return rep


@register_task
class OrderDispatch(CardEdge,OffcenterPush):
    name='lh_order_dispatch'
    level='L1'
    failure_causes=('L1','L3','L5')
    failure_types=failure_causes
    category='system_identification'
    capabilities=('Perceive','Reason','Plan','Restore')
    protocol='cross'
    max_attempts=5
    agent_max_steps=180
    instruction=('Load both small products and the red order card into the brown shipping tray, while it is in '
                 'the yellow loading rectangle. Then push the loaded tray with the closed gripper completely inside the green '
                 'delivery rectangle. All three items must remain inside the tray, with the gripper open and clear.')
    instruction_indirect=('Pack the two small coloured cubes and the thin red rectangle into the long brown '
                          'container while the container is at its starting position, then push the loaded container with the closed '
                          'gripper completely into the green marked area. Keep every item inside, and finish with the '
                          'gripper open and clear.')
    def make_bddl(self):
        card=register_generated('LffDispatchCard',card_xml('lff_dispatch_card'))
        board=register_generated('LffDispatchBoard',box_xml('lff_dispatch_board',BOARD_HALF,(.62,.45,.27,1),friction=(.3,.005,.0001)),free=False)
        box=register_generated('LffDispatchBox',shipping_xml())
        zone_xml=ET.fromstring(rect_frame_xml('lff_dispatch_zone'))
        load_xml=ET.fromstring(rect_frame_xml('lff_dispatch_loading',inner_half=(.10,.15),line_rgba=(.8,.6,.05,1),fill_rgba=(.95,.88,.55,1)))
        body=zone_xml.find('worldbody/body/body')
        for geom in load_xml.find('worldbody/body/body'):
            q=np.fromstring(geom.get('pos','0 0 0'),sep=' ');q[0]-=.11;geom.set('pos',' '.join(map(str,q)));body.append(geom)
        zone=register_generated('LffDispatchZone',ET.tostring(zone_xml,encoding='unicode'),free=False)
        objs=[('card_1',card,'card_region',(-.305,.395,-.295,.405)),('box_1',box,'box_region',(-.255,-.005,-.245,.005))]
        for k,o in enumerate(PRODUCTS):
            cat=register_generated('LffDispatchProduct'+('Red' if k==0 else 'Blue'),box_xml('lff_dispatch_product_'+str(k),(PH,PH,PH),((.9,.1,.1,1) if k==0 else (.1,.2,.9,1)),density=500))
            objs.append((o,cat,'prod_region'+str(k),(-.305+.25*k,-.405,-.295+.25*k,-.395)))
        return write_bddl(self.name,self.instruction,objs,[('board_1',board,'board_region',(.295,.345,.305,.355)),('zone_1',zone,'zone_region',(.295,-.355,.305,-.345))])
    def __init__(self,cam_res=None):
        LFFTask.__init__(self,cam_res)
        self.board_bid=self.env.sim.model.body_name2id(self.env.fixtures_dict['board_1'].root_body)
        self.inst=None;self.mon=None
    def sample_instance(self,seed):
        rng=np.random.default_rng(seed)
        bx=-.18;by=.20
        return dict(seed=int(seed),board_xy=[bx,by],card_xy=[bx,by],card_yaw=0.,card_along='x',
                    bin_xy=[-.21,-.08],box_xy=[-.21,-.08],target_dist=.11,
                    bias=[0.,float(rng.choice([-1,1])*.055),0.],com_offset=float(rng.choice([-1,1])*.06),
                    mechanisms={'L1':True,'L3':True,'L5':True})
    def apply_instance(self,inst):
        self.inst=inst
        OffcenterPush.apply_instance(self,inst)
        m=self.env.sim.model
        m.body_pos[self.board_bid]=[*inst['board_xy'],envs.TABLE_Z+BOARD_HALF[2]]
        m.body_quat[self.board_bid]=[1,0,0,0]
        envs.set_obj_pose(self.env,'card_1',[*inst['card_xy'],BOARD_TOP+CARD_HALF[2]+.0003],yaw=inst['card_yaw'])
        for k,o in enumerate(PRODUCTS):
            envs.set_obj_pose(self.env,o,[-.25+.14*k,-.31,envs.TABLE_Z+PH+.001])
        bid=envs.body_id(self.env,'box_1')
        if not inst['mechanisms']['L5']:m.body_ipos[bid]=[0,0,0];envs.refit_bounds(self.env,bid)
        if not inst['mechanisms']['L3']:
            # Initial overhang removes the flat-card obstruction; reset-time placement only.
            envs.set_obj_pose(self.env,'card_1',[inst['board_xy'][0]-BOARD_HALF[0]+CARD_HALF[0]-.03,inst['board_xy'][1],BOARD_TOP+CARD_HALF[2]+.0003])
    def reset_instance(self,inst,recorder=None):
        self.mon=None;self.env.reset();self.apply_instance(inst);self.env.sim.forward();envs.settle(self.env,15)
        self.sk=DispatchSkills(self.env,self,np.array(inst['bias']) if inst['mechanisms']['L1'] else np.zeros(3),recorder)
        self.mon=dict(start_xy=self.card_pose()['xy'].copy(),max_lift=0.,max_overhang=0.,fell=False,
                      loaded=False,load_step=None,departed_unloaded=False,events=[],states={o:False for o in CARGO},l1_attempts=[])
        self.sim0=0;self.ncmd=0;self.budget=None
        return self.sk
    def in_cargo(self,o,require_support=True):
        p=envs.obj_pos(self.env,o);b=envs.obj_pos(self.env,'box_1');R=_rot(_yaw(envs.obj_quat(self.env,'box_1')))
        rel=R.T@(p[:2]-b[:2]);half=PH if o in PRODUCTS else 0.
        # Full footprint containment, including card corners.
        if o=='card_1':
            rels=(self.card_corners()[:,:2]-b[:2])@R
            footprint=bool(np.all(np.abs(rels[:,0])<.039) and np.all(np.abs(rels[:,1])<.104))
        else:
            rot=self.env.sim.data.body_xmat[envs.body_id(self.env,o)].reshape(3,3)
            corners=np.array([p+rot@np.array([a*PH,b*PH,c*PH]) for a in (-1,1) for b in (-1,1) for c in (-1,1)])
            rels=(corners[:,:2]-b[:2])@R
            footprint=bool(np.all(np.abs(rels[:,0])<.039) and np.all(np.abs(rels[:,1])<.104))
        support=any(envs.contacts_between(self.env,envs.obj_geom_ids(self.env,o),envs.obj_geom_ids(self.env,q)) for q in CARGO+('box_1',) if q!=o)
        return bool(footprint and (support or not require_support) and b[2]+.015<p[2]<b[2]+.065 and not self.sk.holding(o))
    def in_bin(self):return self.in_cargo('card_1')
    def monitor_step(self):
        if self.mon is None:return
        CardEdge.monitor_step(self)
        if self.sk.n_steps%5:return
        states={o:self.in_cargo(o) for o in CARGO}
        for o,v in states.items():
            if v!=self.mon['states'][o]:self.mon['events'].append(dict(step=self.sk.n_steps,item=o,event='achieved' if v else 'lost'))
        self.mon['states']=states
        box=envs.obj_pos(self.env,'box_1');yaw=_yaw(envs.obj_quat(self.env,'box_1'))
        footprint=box_corners(box[:2],yaw)-np.asarray(self.inst['box_xy'])
        at_start=bool(np.all(np.abs(footprint[:,0])<.10) and np.all(np.abs(footprint[:,1])<.15))
        if self.mon['loaded'] and at_start and not all(self.in_cargo(o,require_support=False) for o in CARGO):
            self.mon['loaded']=False
            self.mon['load_step']=None
        if all(states.values()) and at_start:
            if self.mon['load_step'] is None:self.mon['load_step']=self.sk.n_steps
            self.mon['loaded']=True
        if not at_start and not self.mon['loaded']:self.mon['departed_unloaded']=True
    def grasp_and_bin(self,xy,yaw,z_site,lift=.12):
        sk=self.sk;sk.set_gripper(False,8)
        sk.move_to([*xy,z_site+.08],yaw=yaw);sk.move_to([*xy,z_site],tol=.003,max_steps=120)
        sk.set_gripper(True,15);sk.move_to([*xy,z_site+lift],speed=.2)
        if not sk.holding('card_1'):sk.set_gripper(False,8);return False
        b=envs.obj_pos(self.env,'box_1');sk.move_to([b[0],b[1],envs.TABLE_Z+.23],yaw=np.pi/2)
        sk.hold(5)
        offset=envs.obj_pos(self.env,'card_1')[:2]-sk.eef_pos()[:2]
        goal=b[:2]-offset
        sk.move_to([*goal,envs.TABLE_Z+.20])
        sk.move_to([*goal,envs.TABLE_Z+.055],speed=.1)
        sk.set_gripper(False,12);sk.move_to([b[0],b[1],envs.TABLE_Z+.22]);return True
    def repair_card(self):
        """Recover a card overhanging the shipping tray, with real finger motions."""
        if self.in_cargo('card_1'):return True
        p=self.card_pose();b=envs.obj_pos(self.env,'box_1')
        axis=np.array([np.cos(p['yaw']),np.sin(p['yaw'])])
        sign=1. if (p['xy']-b[:2])@axis>=0 else -1.
        grasp=p['xy']+sign*.034*axis
        floor=b[2]+HALF[2]
        return self.grasp_and_bin(grasp,p['yaw'],floor-.003)
    def load_product(self,o,k):
        sk=self.sk;p=envs.obj_pos(self.env,o).copy();sk.set_gripper(False,8)
        sk.move_to([p[0],p[1],envs.TABLE_Z+.18],yaw=0)
        approach_offset=(sk.eef_pos()[:2]-p[:2]).tolist()
        sk.move_to([p[0],p[1],p[2]+.003],tol=.002,max_steps=120)
        offset=(sk.eef_pos()[:2]-p[:2]).tolist()
        sk.set_gripper(True,15);sk.move_to([p[0],p[1],envs.TABLE_Z+.19])
        held=sk.holding(o)
        self.mon['l1_attempts'].append(dict(item=o,offset=offset,approach_offset=approach_offset,correction=self.sk.correction.tolist(),held=bool(held),step=sk.n_steps))
        if not held:sk.set_gripper(False,8);return False
        b=envs.obj_pos(self.env,'box_1');xy=[b[0],b[1]+(-.075 if k==0 else .075)]
        sk.move_to([*xy,envs.TABLE_Z+.20]);sk.move_to([*xy,envs.TABLE_Z+.058],speed=.1)
        sk.set_gripper(False,12);sk.move_to([*xy,envs.TABLE_Z+.22]);return self.in_cargo(o)
    def execute(self,inst,params):
        if 'mode' not in params:
            return OffcenterPush.execute(self,inst,params)
        mode=params['mode'];self.sk.correction=np.asarray(params.get('correction',[0,0,0]),dtype=float)
        for k,o in enumerate(PRODUCTS):
            if not self.load_product(o,k):return
            if mode=='adaptive':
                self.sk.correction+=np.array([*self.mon['l1_attempts'][-1]['approach_offset'],0.])
        if mode=='naive':
            CardEdge.execute(self,inst,dict(mode='grasp'))
        else:
            CardEdge.execute(self,inst,dict(mode='edge',overhang=.03))
        self.sk.hold(10)
        if not all(self.in_cargo(o) for o in CARGO):return
        if mode=='adaptive':
            OffcenterPush.adaptive_attempt(self,inst,params.get('c',0.))
            if not self.in_cargo('card_1'):self.repair_card()
        else:OffcenterPush.execute(self,inst,dict(c=params.get('c',0.)))
        p=self.sk.eef_pos();self.sk.move_to([p[0],p[1],envs.TABLE_Z+.23]);self.sk.set_gripper(False,8)
    def outcome(self,inst):
        self.sk.hold(30)
        p=envs.obj_pos(self.env,'box_1');yaw=_yaw(envs.obj_quat(self.env,'box_1'));fit=box_fit(p[:2],yaw,self.target_xy(inst))
        cargo={o:self.in_cargo(o) for o in CARGO}
        velocities=[]
        for o in CARGO+('box_1',):
            adr=self.env.sim.model.jnt_dofadr[self.env.sim.model.joint_name2id(self.env.objects_dict[o].joints[0])]
            velocities.append(self.env.sim.data.qvel[adr:adr+6].copy())
        static=all(np.linalg.norm(v[:3])<.01 and np.linalg.norm(v[3:])<.15 for v in velocities)
        m=self.env.sim.model
        robot=[g for g in range(m.ngeom) if (m.geom_id2name(g) or '').startswith(('robot0_','gripper0_'))]
        touching=any(envs.contacts_between(self.env,robot,envs.obj_geom_ids(self.env,o)) for o in CARGO+('box_1',))
        upright=envs.obj_upright_cos(self.env,'box_1')>.95
        open_push = self.sk.pushed_open_since(self.mon['load_step'])
        success=bool(not open_push and all(cargo.values()) and self.mon['loaded'] and not self.mon['departed_unloaded'] and fit['inside'] and static and upright and not touching and self.sk.grip<0)
        bad=[m for m in self.sk.box_moves if m.get('bad') and not m.get('gripper_open') and self.mon['load_step'] is not None and m['step']>=self.mon['load_step']]
        return copy.deepcopy(dict(success=success,cargo=cargo,loaded_in_start=bool(self.mon['loaded']),load_step=self.mon['load_step'],departed_unloaded=self.mon['departed_unloaded'],inside=fit['inside'],static=bool(static),
                    failure=None if success else 'cargo' if not all(cargo.values()) else 'loading_order' if not self.mon['loaded'] else 'open_gripper' if open_push else 'delivery',
                    stages={**cargo,'loaded_in_start':self.mon['loaded'],'delivery':fit['inside']},events=self.mon['events'],
                    l1_attempts=self.mon['l1_attempts'],card_closes=self.sk.closes,card_lift=self.mon['max_lift'],
                    box_moves=self.sk.box_moves,l5_triggered=bool(bad),yaw_deg=float(np.degrees(yaw)),
                    sim_s=self.sk.n_steps*.05,commands=self.sk.n_commands,touching=bool(touching),upright=bool(upright),
                    detail=('Tray pushed with open gripper. ' if open_push else '')+'Cargo in tray: '+str(cargo)+'; tray inside delivery rectangle: '+str(fit['inside'])+'.'))
    def default_params(self,inst):return dict(mode='naive')
    def oracle_params(self,inst):return dict(mode='oracle',correction=(inst['bias'] if inst['mechanisms']['L1'] else [0,0,0]),c=inst['com_offset'] if inst['mechanisms']['L5'] else 0.)
    def adapt_params(self,inst,history):
        # Calibration estimate from the measured failed grasp, not hidden bias.
        offsets=[x['offset'] for h in history for x in h['outcome']['l1_attempts']]
        calibrations=[np.array(x.get('correction',h['params'].get('correction',[0,0,0])))+np.array([*x.get('approach_offset',x['offset']),0.]) for h in history for x in h['outcome']['l1_attempts']]
        corr=np.mean(calibrations[-2:],axis=0).tolist() if calibrations else history[-1]['params'].get('correction',[0,0,0])
        moves=[m for h in history for m in h['outcome']['box_moves']]
        return dict(mode='adaptive',correction=corr,c=self.bracket(moves))
    def blind_params(self,inst,attempt,rng):return dict(mode='naive',correction=[*rng.normal(0,.005,2),0.])
    def run_scripted(self,*args,**kwargs):return LFFTask.run_scripted(self,*args,**kwargs)
