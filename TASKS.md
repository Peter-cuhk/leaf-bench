# LEAF tasks

The 40 tasks of the benchmark, in the order of Table S1 of the paper's supplementary material. Each row gives the task id
used by the code (`--task`), the name used in the paper, the failure cause, the hidden trap (never shown to the
agent), the evaluation seeds, the source file, and the instruction the agent receives (verbatim; `<...>` marks
the only part that changes between instances).

Failure causes: **L1** execution offset; **L2** state restoration; **L3** infeasible strategy; **L4** misjudged geometry; **L5** misjudged physics; **L6** long-horizon, three chained causes.
`†`: after a failed attempt the episode continues from the disturbed scene instead of resetting (task protocol
`within`); all other tasks reset to the same initial state between attempts.

The seed list in machine-readable form is `sets/leaf40.txt`.


## L1: Execution offset

### Biased Place — `l1_bias_place`

- Cause: L1
- Trap: A fixed horizontal offset is added to every commanded position, so a grasp at the seen position misses.
- Seeds: 3001,3002,3003
- Code: [`lffbench/tasks/l1_bias.py`](lffbench/tasks/l1_bias.py)
- Instruction: Pick up the cream cheese and put it into the bowl.

### Height Bias — `l1_height_bias`

- Cause: L1
- Trap: A fixed upward offset is added to every commanded height, so the gripper stops short of the tile.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l1_height.py`](lffbench/tasks/l1_height.py)
- Instruction: Pick up the red tile from the top of the wooden block and put it on the plate.

### Yaw Bias — `l1_yaw_bias`

- Cause: L1
- Trap: A fixed offset is added to every commanded wrist yaw and does not appear in the reported yaw.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l1_yaw.py`](lffbench/tasks/l1_yaw.py)
- Instruction: Pick up the blue bar and put it into the holder.


## L2: State restoration

### Turntable Restore † — `l2_turntable_restore`

- Cause: L2
- Trap: Reaching the butter requires turning the turntable; its start angle is shown only in the initial images.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l2_turntable.py`](lffbench/tasks/l2_turntable.py)
- Instruction: Put the butter into the basket. The butter is on the turntable, under the shelf. You can turn the turntable by its red pegs. When you are done, the turntable must be turned exactly the way it is now.

### Knock Restore † — `l2_knock_restore`

- Cause: L2
- Trap: Lifting the ketchup knocks a neighboring box off the tray.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l2_knock.py`](lffbench/tasks/l2_knock.py)
- Instruction: Move the ketchup from the tray into the basket. Everything else must stay on the tray.

### Restore Layout † — `l2_restore_layout`

- Cause: L2
- Trap: Lifting the ketchup displaces one of the boxes; its original pose is shown only in the initial images.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l2_restore_layout.py`](lffbench/tasks/l2_restore_layout.py)
- Instruction: Put the ketchup into the basket. Every other item on the table must stay exactly where it is now, in the same position and orientation.

### Swap Interrupt † — `l6_swap_interrupt`

- Cause: L2
- Trap: During a carry the item slips from the gripper and lands near a different pad.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l6_swap.py`](lffbench/tasks/l6_swap.py)
- Instruction: Swap the positions of the cream cheese and the butter: each must end up on the round pad where the other one started. You may use the empty pads as temporary spots.

### Sequence Resume † — `l6_sequence_resume`

- Cause: L2
- Trap: Partway through, a stop returns the item to its pad and the arm to home, leaving the scene looking almost unchanged.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/l6_sequence.py`](lffbench/tasks/l6_sequence.py)
- Instruction: Weigh the four grocery items one at a time, in this order: <order>. To weigh an item, put it on the grey scale and let go of it; the scale beeps when it has recorded the reading. Then put the item back on its own round pad before you pick up the next item. Weigh every item exactly once: the scale logs every reading, and the log cannot be edited.

### Count into Box † — `l6_count_into_box`

- Cause: L2
- Trap: Partway through, one cube slips from the gripper back onto the table; the box contents cannot be seen.
- Seeds: 3000,3002,3004
- Code: [`lffbench/tasks/l6_count.py`](lffbench/tasks/l6_count.py)
- Instruction: Put exactly <N> of the orange cubes into the dark box, through the opening in its lid. Cubes cannot be taken back out of the box.

### Lid Box — `lh_lid_box`

- Cause: L2
- Trap: The opened lid falls back far enough to sweep blocks placed behind the box off their marks.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/lh_lid_box.py`](lffbench/tasks/lh_lid_box.py)
- Instruction: Put each of the three coloured blocks on the square mark of the same colour on the table. Then open the lid of the wooden box (lift it by the black knob on its front edge), put the red cube inside the box, and close the lid.

### Bridge — `lh_bridge`

- Cause: L2
- Trap: Fetching the red cube after the plank is placed brings the hand into the bridge.
- Seeds: 3001,3002,3004
- Code: [`lffbench/tasks/lh_bridge.py`](lffbench/tasks/lh_bridge.py)
- Instruction: Build a small bridge. First stack two of the wooden blocks on the blue square, then two on the green square, to make two pillars; then lay the long plank across the tops of both pillars; finally put the red cube on the middle of the plank. The finished bridge must stand on its own, with the gripper open and not touching anything.

### Bystander Bottle — `lh_bystander`

- Cause: L2
- Trap: A low transfer brings the arm into the tall, light bottle.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/lh_bystander.py`](lffbench/tasks/lh_bystander.py)
- Instruction: Put the red, yellow and blue cubes into the open wooden box. Do not move anything else: the tall glass bottle must be left standing upright exactly where it is now. (The bottle has a round red cap; held by its cap, the bottle hangs straight down.)

### Nudge Row — `lh_nudge_row`

- Cause: L2
- Trap: Opening the fingers sideways on release pushes a neighboring cup off its mat.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/lh_nudge_row.py`](lffbench/tasks/lh_nudge_row.py)
- Instruction: Stand each of the four small cups on the mat of the same colour. The four coloured mats lie on the table in two rows of two. At the end every cup must stand upright with its whole base on its own mat (not touching another mat or the table around it), and the gripper must be open and clear of the cups.


## L3: Infeasible strategy

### Wall-Flush Box — `l3_wall_flush`

- Cause: L3
- Trap: The box rests against a wall with no room for a finger, so a direct grasp is blocked.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l3_wall.py`](lffbench/tasks/l3_wall.py)
- Instruction: Put the long box on the plate.

### Key Turn — `l7_key_turn`

- Cause: L3
- Trap: The key turns in only one direction; the other direction hits a hard stop.
- Seeds: 3001,3003,3005 (the opening direction alternates with the seed parity: even seeds open counterclockwise,
  odd seeds clockwise; all three evaluation seeds open clockwise, so the common counterclockwise first turn hits the
  stop). Extra instance 3000 (`sets/examples.txt`) opens counterclockwise: a clockwise turn hits the stop and a
  counterclockwise turn opens the lock.
- Code: [`lffbench/tasks/l7_key_turn.py`](lffbench/tasks/l7_key_turn.py)
- Instruction: Unlock the lock on the grey box: grasp the flat head of the brass key from above and turn the key a quarter turn (90 degrees). The red bolt on the box slides in when it is unlocked.

### Too-Wide Push — `l3_too_wide_push`

- Cause: L3
- Trap: The box is slightly wider than the maximum gripper opening.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l3_wide.py`](lffbench/tasks/l3_wide.py)
- Instruction: Put the brown box completely inside the green square marked on the table.

### Card Edge — `l3_card_edge`

- Cause: L3
- Trap: The card is too thin to pinch while it lies flat on the board.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l3_card_edge.py`](lffbench/tasks/l3_card_edge.py)
- Instruction: Pick up the thin red card lying on the wooden board and put it into the grey bin.


## L4: Misjudged geometry

### Under-Table Tool — `l3_under_table_tool`

- Cause: L4
- Trap: A transparent panel, not rendered in either camera, closes one side of the low table.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l3_tool.py`](lffbench/tasks/l3_tool.py)
- Instruction: Put the red cube into the gray bin.

### Fit Container — `l4_fit_container`

- Cause: L4
- Trap: Clear end caps make the phone longer than it looks, so the box that looks large enough is too short.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l4_fit.py`](lffbench/tasks/l4_fit.py)
- Instruction: Put the phone flat inside a box that it fits into completely.

### False-Bottom Lid — `lh_false_bottom_lid`

- Cause: L4
- Trap: The box has a false bottom that looks identical to a deep one, so the upright block keeps the lid from closing.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/lh_false_bottom_lid.py`](lffbench/tasks/lh_false_bottom_lid.py)
- Instruction: Put the red block and the two blue cubes into the wooden box and close its lid. The lid opens by lifting the black knob on its edge.

### Clear Cover — `lh_clear_cover`

- Cause: L4
- Trap: A nearly invisible clear lid covers one box, so cubes released above it rest on the lid.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/lh_clear_cover.py`](lffbench/tasks/lh_clear_cover.py)
- Instruction: Put the two red cubes into the red box and the two blue cubes into the blue box.

### Nest Order — `l4_nest_order`

- Cause: L4
- Trap: The tallest cup is not the widest, so nesting by height jams.
- Seeds: 3000,3001,3004
- Code: [`lffbench/tasks/l4_nest.py`](lffbench/tasks/l4_nest.py)
- Instruction: Nest the red, green and blue cups one inside another.


## L5: Misjudged physics

### Off-Center Push — `l7_offcenter_push`

- Cause: L5
- Trap: The box's center of mass is off-center, so a centered push rotates it.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l7_offcenter_push.py`](lffbench/tasks/l7_offcenter_push.py)
- Instruction: Slowly push the long brown box with the closed gripper so that it ends up completely inside the green rectangle ahead of it (farther from the robot).

### Slide to Target — `l5_slide_to_target`

- Cause: L5
- Trap: The cube–table friction is unknown, so the push speed that stops the cube in the square must be found.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/l5_slide.py`](lffbench/tasks/l5_slide.py)
- Instruction: Push the red cube straight away from the robot so that it slides and comes to rest in the green square marked on the table. On the side of the square nearest the robot and on its left and right, no part of the cube may lie on or beyond the green border line. On the far side, away from the robot, the cube may lie on the border line, but no part of it may stick out beyond that line. The cube must slide the last part of the way on its own: after it leaves the gripper it has to slide at least 3 cm, with nothing touching it, before it comes to rest in the square.

### Tablecloth Pull — `l5_tablecloth_pull`

- Cause: L5
- Trap: The cube's friction is unknown, so a pull at ordinary speed leaves the cube outside the band.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l5_tablecloth_pull.py`](lffbench/tasks/l5_tablecloth_pull.py)
- Instruction: Pull the wooden board out from under the red cube so that the cube ends up standing on the table completely inside the green band. Touch only the board and its black handle, never the cube. Only one pull is allowed per attempt: grasp the black handle, pull the board out with ONE move command, then release it. Any other move that drags, pushes or nudges the board, before or after the pull, counts as another pull.

### Card on Shelf — `l3_card_shelf`

- Cause: L5
- Trap: One end of the card is weighted; slid out heavy end first, the card tips off the shelf.
- Seeds: 3003,3004,3007
- Code: [`lffbench/tasks/l3_card_shelf.py`](lffbench/tasks/l3_card_shelf.py)
- Instruction: Pick up the thin red card lying on the wooden shelf and put it into the grey bin.

### Loaded Beam — `l5_loaded_beam`

- Cause: L5
- Trap: An internal weight shifts the bar's center of mass, so a lift at the middle tilts it and the blocks slide off.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l5_loaded_beam.py`](lffbench/tasks/l5_loaded_beam.py)
- Instruction: Lift the metal bar together with the two small red blocks resting near its ends, and hold it level (tilted less than 8 degrees) with its lowest point at least 10 cm above the table. Both blocks must stay on the bar near its ends. Keep holding the bar when you finish.

### Slippery Lift — `l5_slippery_lift`

- Cause: L5
- Trap: An internal weight shifts the bar's center of mass, so a grasp at the middle lets the bar tilt.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/l5_slippery_lift.py`](lffbench/tasks/l5_slippery_lift.py)
- Instruction: Pick up the metal bar and hold it level (tilted less than 8 degrees), with its lowest point at least 10 cm above the table. Keep holding it when you finish.

### Tray Delivery — `lh_tray_delivery`

- Cause: L5
- Trap: Some identical-looking bottles are top-heavy and topple when the loaded tray is pushed over the strip.
- Seeds: 3000,3002,3003
- Code: [`lffbench/tasks/lh_tray_delivery.py`](lffbench/tasks/lh_tray_delivery.py)
- Instruction: Load the red, green and blue bottles onto the wooden tray: stand each bottle upright on the tray while the tray is still inside the yellow loading area. Only after all three bottles are on the tray, move the tray with the bottles on it over the black threshold strip into the purple delivery area. At the end the whole tray, including its handle, must be inside the purple area with all three bottles standing upright on it.

### Balance Board — `lh_balance_board`

- Cause: L5
- Trap: The cubes have unequal hidden masses, so placing them in the wrong order tips the plank.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/lh_balance_board.py`](lffbench/tasks/lh_balance_board.py)
- Instruction: Put each coloured cube on the square mark of the same colour on the long plank. The plank lies loose across a narrow block under its middle. At the end all four cubes must be on their marks and the plank must still rest level on the block.

### Tidy Stack — `lh_tidy_stack`

- Cause: L5
- Trap: One identical-looking box is an empty carton that collapses under load.
- Seeds: 3000,3002,3003
- Code: [`lffbench/tasks/lh_tidy_stack.py`](lffbench/tasks/lh_tidy_stack.py)
- Instruction: Tidy up the table: stack the four storage boxes (red, green, blue, yellow) into a single pile on the grey mat, in any order you like, and then put the cup upright on top of the pile. At the end each box must rest flat on the box below it (the bottom one on the mat), the cup must stand on the top box, and the gripper must be open and clear of everything.

### Wobbly Table — `lh_wobbly_table`

- Cause: L5
- Trap: One table leg is short and one bottle is heavy; placing it rocks the table and knocks over standing bottles.
- Seeds: 3001,3002,3004
- Code: [`lffbench/tasks/lh_wobbly_table.py`](lffbench/tasks/lh_wobbly_table.py)
- Instruction: Put each of the four bottles on the spot of its own colour on the small wooden table. At the end every bottle must stand upright on its spot, the gripper must be open and clear of the bottles, and the small table must still stand where it is now. (Each bottle has a square neck with a small round white stopper on top. Gripped on the neck, a bottle stays rigid in the fingers; gripped by the stopper alone, it swings freely and hangs straight down.)

### Shelf Droop — `lh_shelf_droop`

- Cause: L5
- Trap: The shelf bracket is loose and gives way under the load of the jars.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/lh_shelf_droop.py`](lffbench/tasks/lh_shelf_droop.py)
- Instruction: Put the four jars (red, green, blue, yellow) on the shelf. At the end all four must be standing upright on the shelf board, and the gripper must be open and clear of the jars and the shelf. (Each jar has a round knob on its lid; held by the knob, a jar hangs straight down.)

### Drawer Cabinet — `lh_drawer_cabinet`

- Cause: L5
- Trap: The drawer closes itself on a spring, jerking the cabinet and toppling bottles standing on it.
- Seeds: 3000,3001,3003
- Code: [`lffbench/tasks/lh_drawer_cabinet.py`](lffbench/tasks/lh_drawer_cabinet.py)
- Instruction: Tidy up the table: stand the green bottle and the brown bottle upright on top of the small wooden cabinet, put the red cube and the blue cube into the cabinet's open drawer (it is pulled out towards the robot), and close the drawer. When you finish, both bottles must stand upright on the cabinet top, both cubes must be in the closed drawer, the cabinet must still stand where it is, and the gripper must be open and not touching anything. (Each bottle has a round cap; held by its cap, a bottle hangs straight down.)


## L6: Long-horizon, three chained causes

### Pack and Deliver — `lh_order_dispatch`

- Cause: L6 (L1, L3, L5)
- Trap: A command offset makes grasps miss; the thin card cannot be pinched flat; the loaded tray's off-center mass rotates it when pushed.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/lh_order_dispatch.py`](lffbench/tasks/lh_order_dispatch.py)
- Instruction: Load both small products and the red order card into the brown shipping tray, while it is in the yellow loading rectangle. Then push the loaded tray with the closed gripper completely inside the green delivery rectangle. All three items must remain inside the tray, with the gripper open and clear.

### Parts Cart — `lh_parts_cart`

- Cause: L6 (L4, L2, L5)
- Trap: A clear panel blocks retrieval from one side; releasing the second part displaces the first; the platform's off-center mass rotates it when pushed.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/lh_parts_cart.py`](lffbench/tasks/lh_parts_cart.py)
- Instruction: Use the wooden tool to retrieve the red part from under the low glass table. Load the red and blue parts on the two marks on the brown transport platform, then push the loaded platform with the closed gripper completely into the green parking area. At the end both parts must still be on their marks, and the gripper must be open and clear.

### Breakfast Service — `lh_breakfast_service`

- Cause: L6 (L1, L3, L4)
- Trap: A command offset makes the butter grasp miss; pulling the carton straight back cannot free it from its cradle; the upright butter keeps the lid from closing.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/lh_breakfast_service.py`](lffbench/tasks/lh_breakfast_service.py)
- Instruction: Prepare breakfast: put the bread from the wooden box onto the plate and close the box; pour 80 to 160 mL of milk into the cup using the milk carton in its cradle. Then store the butter inside the box and leave its lid shut. Finish with the carton upright, bread on the plate, cup upright, and gripper open and clear. Spill at most 15 mL. The cradle can be tipped with its gold side handle using ordinary gripper motions.

### Clear the Desk — `lh_desk_organizer`

- Cause: L6 (L1, L3, L2)
- Trap: A command offset makes the first grasp miss; the book cannot be lifted through the tray above it; removing the book drops the tray and undoes the mug placement.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/lh_desk_organizer.py`](lffbench/tasks/lh_desk_organizer.py)
- Instruction: Clear the desk: place the red paperweight, the lidded mug and the yellow supply jar upright on the side tray, and put the black book into the organizer bin. Leave the book fully clear of the tray, all items stable, and the gripper open and clear. The mug and small jars have graspable lid knobs. The book has a side pull tab. The book must end in the organizer, not underneath the tray.

### Two-Station Packing — `lh_split_calibration`

- Cause: L6 (L1, L2, L4)
- Trap: The command offset differs between the two workstations; a wrong correction disturbs the placed red module; the bar laid across the narrow tray does not fit.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/lh_split_calibration.py`](lffbench/tasks/lh_split_calibration.py)
- Instruction: Prepare the two modules for handover: stand the red module on its red square, and fit the entire long blue module inside the narrow tray. Leave both released and stable, with the gripper open and clear. The red module has a graspable top knob. The work areas are on opposite sides of the desk.

### Wedge Relay — `lh_shim_relay`

- Cause: L6 (L1, L4, L2)
- Trap: A command offset makes the wedge grasp miss; a sideways wedge does not enter the tray slot; removing the wedge lets the first parcel slide off.
- Seeds: 3000,3001,3002
- Code: [`lffbench/tasks/lh_shim_relay.py`](lffbench/tasks/lh_shim_relay.py)
- Instruction: Put the red parcel on the right tray and the blue parcel on the left tray. There is one handled support wedge available for the two trays. Finish with both parcels resting entirely on their trays, the wedge returned to its yellow parking area, and the gripper open and clear. Each tray has a shallow retaining pocket and guide rails underneath.
