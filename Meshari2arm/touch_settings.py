"""All settings of the egg-touching arm (Meshari + Linker Hand O6) in one place - change values here.
Used by arm_model.py, motion_planner.py, egg_tracking.py and touch_egg.py."""
import numpy as np

# ============================== SETTINGS ==============================
EGG_SOURCE = "scene"     # "scene" = the egg in the scene: with the REAL camera (scripts/start_all.sh, twin mode)
                         #           this is the twin egg that follows the real egg; with --test-egg the test egg
                         # "topic" = a PointStamped already in the SIM base_link (EGG_TOPIC), e.g. the sim camera
EGG_TOPIC = "/sim/egg/point"   # only for EGG_SOURCE="topic" (the real /egg/point is NOT in sim coordinates)
STEADY_S = 0.8           # the egg must stay still this long before the arm moves
STEADY_TOLERANCE = 0.005 # "still" = moves less than this (m)
WAIT_FOR_EGG_S = 60.0    # (CONTINUOUS = False only) give up if no still egg is seen within this time
CONTINUOUS = True        # keep running: touch the egg, wait RETOUCH_DELAY_S, look where the egg is NOW and touch it
                         # again, and so on (run the script again to stop). False = one egg, then the script ends.
RETOUCH_DELAY_S = 5.0    # after a touch (arm back down), wait this long, then look for the egg again
                         # (if the egg has been MOVED to a new place meanwhile, the arm goes at once)
STABILITY_WINDOW_S = 2.0 # several eggs: choose the one detected the largest share of this window (the steadiest)
MIN_STABILITY = 0.5      # an egg detected less than this share of the window (comes and goes) is never chosen
MIN_AVG_SCORE_TOUCHED = 0.70  # the egg the arm has already touched is REMEMBERED and followed (also when moved) as
                         # long as the camera keeps seeing it; for it this lower average score is enough - a real egg
                         # up on a can scored only ~0.77, the same as the look-alike ball, so scores alone cannot
                         # tell them apart, but "the one I touched" can
MIN_AVG_SCORE_LEADER = 0.75  # several eggs in view: one that averages at least this AND at least LEAD_MARGIN more
LEAD_MARGIN = 0.03       # than every other egg is clearly the real one (egg on a can 0.78 vs object on the table 0.74)
MIN_AVG_SCORE = 0.80     # real camera: an egg whose AVERAGE detection score over the window is below this is a
                         # look-alike (the white ping-pong ball scored 0.70-0.90, mean 0.77; the real egg mean 0.90)
SCORES_TOPICS = ("/egg/points", "/egg/scores")   # from the egg detector (free_detector/ or ros2/egg_xyz.py): the real eggs and their detection scores
REAL_TO_SIM_XY = (0.1306, -0.043)   # real base_link -> sim, as the twin does (CAMERA_SLOT_XYZ - REAL_CAMERA_XY)
SCORE_MATCH_M = 0.04     # a sim egg gets the score of the real detection this close (x, y) to it
TRACK_RADIUS = 0.03      # detections this close in consecutive frames = the same egg
LOST_RADIUS = 0.20       # while the arm goes TO the egg: an egg seen within this of the locked spot is FOLLOWED (re-plan on
                         # the move); none seen within it = egg lost (the arm stops and holds)
RETARGET_RADIUS = 0.008  # ... the egg seen this far (or more) from where the arm is going = it MOVED: the arm re-plans
RETARGET_CONFIRM_S = 0.15  # from where it is to the new spot at once (no stop) once the move is seen this long
RETARGET_HIDDEN_RADIUS = 0.05  # pick: once the hand is above the egg it hides it from the camera (readings jump ~3 cm)
                               # - only a move bigger than this is followed then
                         # (8 mm: more than the camera noise; the egg rolls easily, so small moves count)
TOUCH_IK_TRIES_QUICK = 60  # random start poses for the touch pose when re-planning on the move (fast)
LOST_CONFIRM_S = 0.3     # ... for this long -> the arm stops and HOLDS where it is, then goes from there to the next
                         # egg it sees (with the real camera this watches the camera's detections directly, not the
                         # twin egg, which stays visible 1 s after the camera loses it)
HANDLED_RADIUS = 0.005   # an egg the arm could NOT touch safely is tried again as soon as it moves more than this
                         # (= STEADY_TOLERANCE: any change bigger than the detection noise)
HANDLED_FORGET_S = 2.0   # ... or until it has been out of view this long
EGG_PRIMS = ["/World/TestEgg"] + [f"/World/TwinEgg{k}" for k in range(1, 6)]
ARM = "auto"             # "auto" = the arm closer to the egg, or "Right" / "Left"

TOUCH_ABOVE_CENTER = 0.022   # fingertip this many m above the egg centre (egg is 44 mm wide -> right on its top)
APPROACH_HEIGHT = 0.06       # the last straight part: the fingertip comes in along the finger from this far away
# Human-like motion: ONE continuous reach (no stops at READY or above the egg, corners rounded), a smooth
# speed-up, fast transport, and slowing down only in the last few cm before the egg (and the same way back)
FAST_SPEED = 0.6             # fingertip peak speed (m/s) far from the egg - a human reach peaks at ~0.6-1 m/s
SLOW_SPEED = 0.2             # fingertip speed (m/s) right at the egg; the minimum-jerk end slows it to 0 by itself
SLOW_NEAR = 0.01             # closer than this to the egg: SLOW_SPEED
SLOW_FAR = 0.04              # farther than this: FAST_SPEED (smooth change in between)
ACCEL = 1.0                  # (no longer used: the minimum-jerk timing in human_timing shapes speed-up / slow-down)
CORNER_RADIUS = 0.06         # corners of the path are rounded with this radius (m), like a human hand path
LIFT_CUT = 0.15              # the fixed rise is followed exactly until this far (m) before READY, then it curves
MAX_JOINT_SPEED_DEG = 180.0  # no arm joint faster than this (deg/s): the hand slows down where the arm swings
JOINT_SPEED_DEG = {"Blade": 90.0, "Shoulder": 90.0}   # lower limits for the heavy shoulder joints, which carry the
                             # whole arm: faster, their drive (max 100 N m) cannot keep up and they fall behind
MIN_SEGMENT_S = 0.5          # shortest time for one straight-line part (used by home_path)
HOLD_S = 0.5                 # seconds the finger stays on the egg
RETURN_S = 1.0               # seconds for the final correction to the exact start angles
TOUCH_IK_TRIES = 300         # random start poses for the touch pose (more = finds a fitting hand pose more often)
PATH_TOLERANCE = 0.01        # the fingertip may leave its straight line by at most this much, else no motion
MAX_TOUCH_ERROR = 0.015     # if IK cannot reach the egg this accurately -> no motion (egg out of reach)

# Table (same values as isaac/meshari_d455.py: TABLE_TOP = camera z 1.153 - 0.20, near edge = -0.043 - 0.20)
TABLE_TOP = 0.953            # table top height in base_link, m
TABLE_NEAR_EDGE_Y = -0.243   # the table starts here (forward = -Y); everything with y below this is over the table
TABLE_CLEARANCE = 0.01       # no part of the hand / arm may come closer than this to the table top -> no motion
TABLE_CENTER_X = 0.13        # table centre (left-right) and width, as in isaac/meshari_d455.py
TABLE_WIDTH = 1.10
TABLE_EDGE_MARGIN = 0.01     # points this close outside the table edges count as over the table

# Egg: only the last TIP_CONTACT_ZONE of the index fingertip may touch it; the palm and the other fingers must stay
# EGG_CLEARANCE away from the egg, modelled lying on the table: round with EGG_RADIUS sideways (half the 57 mm
# length - its heading is not known, so this covers it lying any way) and EGG_HALF_HEIGHT up (half the 44 mm width)
EGG_RADIUS = 0.0285
EGG_HALF_HEIGHT = 0.022
EGG_CLEARANCE = 0.002       # room the chosen touch pose must leave between the egg and the rest of the hand
EGG_PATH_CLEARANCE = 0.001  # the rest of the hand may never come closer than this to the egg on the way
TIP_CONTACT_ZONE = 0.02

# READY pose: where the fixed lift ends, the same every time (fingertip in front of the shoulder,
# just BEFORE the table edge and above the table top), so the rise from arms-down never touches the table
READY_BEHIND_EDGE = 0.02     # fingertip this many m on the robot's side of the table edge
READY_ABOVE_TABLE = 0.10     # fingertip this many m above the table top (lower if not reachable)
READY_HAND_ABOVE_TABLE = 0.03  # at READY the lowest point of the whole hand must be this far above the table top
# Rise with as LITTLE MOVEMENT as possible (inside the joint limits): READY and the way up are optimised once per arm
# (scipy SLSQP, ~1 min) and saved in ready_cache.json next to this file. Minimised: the total joint turning (rad) +
# READY_PATH_WEIGHT x the fingertip's path (m). Each joint moves in ONE direction (home -> one middle pose -> READY,
# corner rounded), every hand / arm point stays READY_KEEPOUT above the table top or behind its near edge, and at
# READY the whole hand is READY_HAND_ABOVE_TABLE above the table, within its width, fingertip at the near edge.
# False (or no scipy) = the old rise: fingertip in a straight line to a fixed READY point.
READY_MIN_MOTION = True
READY_PATH_WEIGHT = 2.0      # 1 m of fingertip travel counts like 2 rad (115 deg) of joint turning
READY_KEEPOUT = 0.02         # m
LIFT_CORNER = (0.3, 0.15, 0.0)   # rounding of the corner at the middle pose (share of each side): tried in this order,
                                 # the first that keeps the table clearance is used (0 = a sharp turn, still no stop)
FAR_AWAY = np.array([9.0, 9.0, 9.0])   # "no egg" for the table checks of the rise
READY_SIDE_WEIGHT = 10.0     # 1 m of sideways swing (hand / wrist / elbow out to the side) counts like 10 rad of
                             # joint turning: the rise stays in front of the body (without it the right arm rose
                             # out to the side like a wing - least joint turning, but not human)
READY_SIDE_RANGE = 0.15      # at READY the fingertip is at most this far (left-right) from where it hangs at rest,
                             # i.e. in front of its own shoulder, so it can still reach the eggs on its side
HOME_TOLERANCE_DEG = 3.0    # arm joints within this of 0 = "arms down" -> use the fixed lift

# The hand (Linker Hand O6): a FIST while the arm moves, only near the egg the INDEX opens (POINT) - the closed
# fingers leave more room to come close to the table; back home the hand opens again. Motor values: % closed.
O6_MOTORS = {"Index": "index_mcp_pitch", "Middle": "middle_mcp_pitch", "Ring": "ring_mcp_pitch",
             "Pinky": "pinky_mcp_pitch", "Thumb_yaw": "thumb_cmc_yaw", "Thumb_pitch": "thumb_cmc_pitch"}
HAND_SHAPES = {
    "open":  {"Index": 0, "Middle": 0, "Ring": 0, "Pinky": 0, "Thumb_yaw": 0, "Thumb_pitch": 0},
    "fist":  {"Index": 100, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 100, "Thumb_pitch": 100},
    "point": {"Index": 0, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 100, "Thumb_pitch": 100},
    # pinch (thumb + index, the other fingers closed) holding the egg BY ITS TWO ENDS (along its 57 mm length): the
    # egg is symmetric about its long axis, so its centre of mass lies on the pinch axis and gravity cannot turn it out
    # of the fingers even if the hand lands a few mm off (across the 44 mm width every mm off made it swing and slip).
    # Found on the O6 model: at "pinch" the index and thumb pads are 57 mm apart, moving head-on (opposition 0.95 of 1)
    "pinch_open": {"Index": 5, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 75, "Thumb_pitch": 0},  # 133 mm
    "pinch": {"Index": 30, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 75, "Thumb_pitch": 40},
    "squeeze": {"Index": 42, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 75, "Thumb_pitch": 57},
}
# What the arm does with the egg: "touch" = poke it with the index fingertip; "pick" = pick it up between thumb and
# index (pinch), lift it, hold it in the air, put it back where it was and let go (pick_planner.py; the egg is a
# virtual, physical egg in the simulation, put where the camera sees the real one)
ARM_TASK = "pick"
PICK_ABOVE = 0.07            # m: the pinch comes straight down onto the egg from this high above its centre
PICK_LIFT = 0.08             # m: how high the egg is lifted
PICK_LIFT_S = 1.2            # s: the lift and the put-down (egg in the hand) take at least this long - a fast lift jerks it out
PICK_HOLD_S = 2.0            # s: held in the air
PICK_SETTLE_S = 0.3          # s: after the fingers have closed / opened, before the arm moves on
PICK_FINGER_TABLE_CLEARANCE = 0.004  # m: thumb / index pads may come this close to the table (they grip the egg at
                             # half its height, 22 mm); every other hand / arm point keeps TABLE_CLEARANCE
PICK_IK_TRIES = 80           # random start poses for the grasp pose
PICK_REUSE_RADIUS = 0.03     # m: the virtual egg lying this close to where the camera sees the egg is picked up where
                             # (and as) it lies - it is not moved there (that would look like a jump)
PICK_AXIS_TOL_DEG = 8.0      # deg: an egg that already lies there is pinched along its long axis within this angle
PICK_GRASP_CANDIDATES = 8    # grasp poses tried (best first) until one has straight moves down to / up from the egg
PUT_BIAS_GAIN = 0.6          # share of the put-back egg's direction error the next put-down corrects (closed loop)
PUT_BIAS_MAX_DEG = 30.0      # the learned put-down correction is kept within this
PICK_LOW_START = 0.10         # m: a re-plan from a fingertip lower than table + this goes back onto the safe rise first
PICK_YAW_PROBE_DEG = 8.0     # deg: first pick of a new egg - the pinch directions around the planned one are tried in
PICK_YAW_PROBE_N = 4         # these steps (up to N each way) and the middle of the pickable range is used
PICK_YAW_PROBE_TRIES = 6     # random IK starts per probe (the grasp just found is the main start pose)
EGG_MASS = 0.062             # kg - the virtual egg
EGG_FRICTION = (0.8, 0.6)    # static / dynamic friction of the egg shell
FINGER_PAD_FRICTION = (1.0, 0.9)   # thumb / index pads: rubber / silicone fingertips (set on those finger segments)
GRIP_PATCH_RADIUS = 0.008    # m: a soft fingertip flattens on the egg -> friction also against TURNING about the pinch
                             # axis (PhysX torsional patch). Without it two point contacts let the egg swing out.
PICK_CENTRE_DZ = 0.0         # m: aim the pinch this much above the egg's axis
EGG_REST_CENTRE_Z = 0.019    # m: the lying (virtual) egg's centre / axis height above the table - measured in the sim
                             # (19, not 22 mm: its pointed end makes it tilt a little); the ends are gripped there
SCS0009_STALL_NM = 0.226     # Feetech SCS0009 (datasheet, 6 V): stall torque 2.3 kg cm
SCS0009_SPEED_DEG = 600.0    # ... no-load speed 0.1 s / 60 deg
FINGER_TRANSMISSION = 2.5    # ASSUMED reduction servo -> finger joint (linkage / tendon): the joint gets 2.5 x the torque
                             # and 1/2.5 of the speed. Measured in the sim: lifting the egg in a pinch needs >= ~0.5 N m
                             # at the thumb / index joints - one SCS0009 driving a finger 1:1 (0.226 N m) lets it slip.
                             # SET THIS TO THE REAL HAND.
FINGER_MAX_TORQUE = SCS0009_STALL_NM * FINGER_TRANSMISSION          # 0.565 N m (applied to the finger drives on start)
FINGER_SPEED_DEG = 0.5 * SCS0009_SPEED_DEG / FINGER_TRANSMISSION    # 120 deg/s under load: a finger closes in ~0.8 s
FINGER_SYNC = True           # all finger servos of a hand move arrive together (timed move); False = each at full speed
FINGER_LEAD_S = 0.15         # the index is fully straight this long BEFORE the hand reaches the point above the egg
CONTROL_HAND = True          # False = the fingers are not moved by this script (hand modelled open, as before)

STIFFNESS = 2000.0          # (only for joints without a motor in JOINT_MOTOR) per deg
DAMPING = 100.0
# The real arm motors: RobStride quasi-direct-drive actuators on CAN (MIT mode on the motor: torque = kp (p_target - p)
# + kd (v_target - v) + feed-forward). The sim drive of every arm joint gets the motor's limits: max torque = PEAK
# torque, max speed = no-load speed, stiffness / damping = the motor's largest MIT gains (kp, kd). Specs (RobStride
# catalogue / user manuals): RS00 14 / 5 N m peak / rated, 315 rpm; RS02 17 / 6 N m, 410 rpm; RS03 60 / 20 N m, 195 rpm.
ROBSTRIDE = {   # peak N m, rated N m, no-load speed deg/s, MIT kp max N m/rad, kd max N m s/rad
    "RS00": {"peak": 14.0, "rated": 5.0, "speed": 315 * 6.0, "kp": 500.0, "kd": 5.0},
    "RS02": {"peak": 17.0, "rated": 6.0, "speed": 410 * 6.0, "kp": 500.0, "kd": 5.0},
    "RS03": {"peak": 60.0, "rated": 20.0, "speed": 195 * 6.0, "kp": 5000.0, "kd": 100.0},
}
# which motor drives which joint on the real arm (from the builder): the two joints at the body RS03, the next three
# RS02, the last two (wrist) RS00
JOINT_MOTOR = {"Blade": "RS03", "Shoulder": "RS03", "Biceps": "RS02", "Elbow": "RS02",
               "Forearm": "RS02", "Wrist_lr": "RS00", "Wrist": "RS00"}
GRAVITY_FEEDFORWARD = True   # cancel the arm's own weight like the real controller will (MIT mode torque feed-forward):
                             # without it the arm sags a few mm (kp is finite) - 7 mm at the egg, enough to spoil a pinch
FEEDFORWARD_VELOCITY = True  # also send each joint the speed it should have (drive target velocity): no lag behind
                             # the planned path (without it: lag = speed x DAMPING / STIFFNESS, up to ~18 deg)
DIR_GAIN = 0.0               # (advice: leave at 0) extra pull inside IK to make the finger point down
JOINT_SPACE_TRANSPORT = True # over the table: one smooth joint-space curve (all joints together, like a human arm)
                             # instead of following a straight fingertip line point by point (False = the old way)
POSTURE_WEIGHT = 0.012       # among the arm poses that reach a point: how strongly to prefer the one closest to the
                             # pose the arm comes from (per rad) - a human keeps the arm's posture and does not twist
                             # forearm / wrist suddenly near the target (was 0.002: the forearm whipped ~50 deg there)
# ======================================================================

ARM_JOINTS = ["Blade", "Shoulder", "Biceps", "Elbow", "Forearm", "Wrist_lr", "Wrist"]
# SAFE ranges (deg, either direction), stricter than the joint limits in the USD: measured on the robot's own meshes,
# bending the elbow more than ~90 deg pushes the forearm housing (Elbow_1) into the upper arm (Biceps_1) - 95 deg:
# 0.5 % of its surface inside, 120 deg: 12 %. On the real prototype that would break the shell.
SAFE_RANGE_DEG = {"Elbow": 90.0}
