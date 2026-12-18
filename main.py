
import time
import cv2

from pathlib import Path
from pynput import keyboard

from vision.camera import Camera
from vision.hand_detector import HandDetector
from control.minecraft_controller import MinecraftController
from gestures.catalog import create_default_catalog
from gestures.common.hand_utils import thumb_index_distance


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "hand_landmarker.task"
)


def draw_status(
    frame,
    control_enabled,
    hand_status,
    movement,
    right_gesture="NONE",
    right_action="NONE",
    right_activation="IDLE",
):
    height, width = frame.shape[:2]

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (width - 10, 157),
        (20, 20, 25),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame,
    )

    control_color = (
        (0, 255, 100)
        if control_enabled
        else (100, 100, 255)
    )

    cv2.putText(
        frame,
        f"CONTROL: {'ON' if control_enabled else 'OFF'}",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        control_color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"HAND: {hand_status}",
        (25, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"MOVEMENT: {movement}",
        (25, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"RIGHT: {right_gesture} | ACTION: {right_action} | {right_activation}",
        (25, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 220, 220),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "F8: Control | F9: GUI cursor | ESC: Close GUI / Exit",
        (width - 300, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def dispatch_right_action(controller, action, gui_open):
    """Route a one-shot right-hand intent according to the current mode."""
    if action == "interact":
        if gui_open:
            controller.click("left", shift=True)
            return "QUICK MOVE"
        controller.click("right")
        return "RIGHT CLICK"

    if action == "next_hotbar":
        if gui_open:
            controller.move_inventory_cursor(1)
            return "NEXT GUI SLOT"
        controller.scroll_hotbar(1)
        return "NEXT HOTBAR SLOT"

    if action == "previous_hotbar":
        if gui_open:
            return None
        controller.scroll_hotbar(-1)
        return "PREVIOUS HOTBAR SLOT"

    if action == "drop_item":
        controller.tap_key("q")
        return "DROP ONE"

    if action == "drop_stack":
        controller.tap_combo(("ctrl", "q"))
        return "DROP STACK"

    return None


def apply_pinch_button_action(controller, action):
    """Translate pinch state edges into held left-button state changes."""
    if action == "left_down":
        return controller.set_mouse_button("left", True)
    if action == "left_up":
        return controller.set_mouse_button("left", False)
    return False


def main():
    camera = None
    detector = None
    controller = None
    listener = None

    gesture_catalog = create_default_catalog()
    left_gestures = gesture_catalog.for_hand("Left")
    right_gestures = gesture_catalog.for_hand("Right")
    open_palm_gesture = gesture_catalog.get("left.open_palm", hand="Left")
    fist_gesture = gesture_catalog.get("left.fist", hand="Left")
    jump_gesture = gesture_catalog.get("left.jump", hand="Left")
    sneak_gesture = gesture_catalog.get("left.sneak", hand="Left")
    camera_movement_gesture = gesture_catalog.get(
        "left.camera_movement", hand="Left"
    )
    right_pinch_gesture = gesture_catalog.get("right.pinch_select", hand="Right")
    right_fist_gesture = gesture_catalog.get("right.block_place", hand="Right")
    right_previous_slot_gesture = gesture_catalog.get(
        "right.previous_hotbar", hand="Right"
    )
    right_action_gestures = tuple(
        gesture_catalog.get(identifier, hand="Right")
        for identifier in (
            "right.interact",
            "right.next_hotbar",
            "right.drop_item",
            "right.previous_hotbar",
        )
    )
    gui_action_gestures = tuple(
        gesture_catalog.get(identifier, hand="Right")
        for identifier in (
            "right.interact",
            "right.next_hotbar",
            "right.drop_item",
        )
    )
    inventory_toggle_gesture = gesture_catalog.get("common.inventory_toggle")

    control_state = {"enabled": False}
    inventory_state = {"open": False}
    gui_mode = {"manual": False}
    last_gui_mode = {"open": False}
    running = {"value": True}
    right_fist_transition_guard = {"frames": 0}
    right_pinch_transition_guard = {"frames": 0}

    try:
        camera = Camera(
            camera_index=0,
            width=640,
            height=480,
            fps=30,
        )

        detector = HandDetector(MODEL_PATH)

        controller = MinecraftController(
            gain_x=1500.0,
            gain_y=1500.0,
            output_fps=120,
            stale_timeout=0.12,
        )

        def on_press(key):
            if key == keyboard.Key.f8:
                control_state["enabled"] = (
                    not control_state["enabled"]
                )

                controller.set_enabled(
                    control_state["enabled"]
                )

                for gesture in gesture_catalog:
                    gesture.reset()
                right_fist_transition_guard["frames"] = 0
                right_pinch_transition_guard["frames"] = 0

                if not control_state["enabled"]:
                    controller.release_all_keys()
                    controller.release_all_buttons()

                if not control_state["enabled"] and inventory_state["open"]:
                    controller.tap_key("e")
                    inventory_state["open"] = False

                print(
                    "Mouse control:",
                    "ON" if control_state["enabled"] else "OFF",
                )

            elif key == keyboard.Key.f9:
                if not control_state["enabled"] and not gui_mode["manual"]:
                    print("Enable control with F8 before toggling GUI cursor mode.")
                    return
                gui_mode["manual"] = not gui_mode["manual"]
                controller.release_all_buttons()
                controller.release_all_keys()
                controller.set_velocity(0.0, 0.0)
                for gesture in gesture_catalog:
                    gesture.reset()
                right_fist_transition_guard["frames"] = 0
                right_pinch_transition_guard["frames"] = 0
                print(
                    "GUI cursor mode:",
                    "ON - press ESC to close the GUI, or F9 to leave cursor mode"
                    if gui_mode["manual"] else "OFF",
                )

            elif key == keyboard.Key.esc:
                if inventory_state["open"] or gui_mode["manual"]:
                    inventory_state["open"] = False
                    gui_mode["manual"] = False
                    controller.release_all_buttons()
                    controller.release_all_keys()
                    controller.set_velocity(0.0, 0.0)
                    for gesture in gesture_catalog:
                        gesture.reset()
                    print("GUI closed; press ESC again to exit the controller.")
                    return
                running["value"] = False
                return False

        listener = keyboard.Listener(on_press=on_press)
        listener.start()

        cv2.namedWindow(
            "Minecraft Motion Controller",
            cv2.WINDOW_NORMAL,
        )

        print("Minecraft Motion Controller started.")
        print("F8: Enable/disable mouse control")
        print("F9: Toggle cursor mode for chest/container screens")
        print("ESC: Close an active GUI, or press ESC again to exit")

        while running["value"]:
            # 1. Read camera frame.
            frame = camera.read()

            # 2. Mirror BEFORE detection.
            frame = cv2.flip(frame, 1)

            # 3. Detect on the mirrored frame.
            result = detector.detect(frame)

            # 4. Draw on that SAME frame.
            detector.draw_landmarks(frame, result)

            hand_status = "NO LEFT HAND"
            movement = "STOPPED"
            right_gesture_label = "NONE"
            right_action_label = "NONE"
            right_activation = "IDLE"
            right_pose_blocks_fist = False

            left_hand = None
            right_detected = False
            right_hand = None

            # 5. Find the physical left hand.
            for index, hand in enumerate(result.hand_landmarks):
                handedness = detector.get_handedness(
                    result,
                    index,
                )

                if handedness == "Left":
                    left_hand = hand

                elif handedness == "Right":
                    right_detected = True
                    right_hand = hand

            # Both open, upright palms together toggle Minecraft inventory (E).
            inventory_toggle = inventory_toggle_gesture.process(
                hands={"Left": left_hand, "Right": right_hand},
            ) if control_state["enabled"] else None
            inventory_changed = False
            if inventory_toggle and inventory_toggle.action == "toggle_inventory":
                inventory_state["open"] = not inventory_state["open"]
                inventory_changed = True
                controller.tap_key("e")
                controller.release_all_buttons()
                controller.set_key_held("w", False)
                controller.set_key_held("shift", False)
                camera_movement_gesture.reset()
                right_pinch_gesture.reset()
                right_fist_gesture.reset()
                right_pinch_transition_guard["frames"] = 0
                controller.set_velocity(0.0, 0.0)

            gui_open = inventory_state["open"] or gui_mode["manual"]
            if gui_open != last_gui_mode["open"]:
                controller.release_all_buttons()
                controller.set_key_held("w", False)
                controller.set_key_held("shift", False)
                controller.set_velocity(0.0, 0.0)
                right_fist_transition_guard["frames"] = 3
                right_pinch_transition_guard["frames"] = 0
                right_pinch_gesture.reset()
                right_fist_gesture.reset()
                camera_movement_gesture.reset()
                for gesture in right_action_gestures:
                    gesture.reset()
                last_gui_mode["open"] = gui_open

            # Route right-hand gestures by mode. Pinch controls the cursor in
            # the prayer inventory and in a manually selected container GUI.
            if (
                control_state["enabled"]
                and right_hand is not None
                and not inventory_changed
                and not inventory_toggle_gesture.is_active
            ):
                active_action_gestures = (
                    gui_action_gestures
                    if gui_open
                    else right_action_gestures
                )
                for gesture in right_action_gestures:
                    if gesture not in active_action_gestures:
                        gesture.reset()
                action_results = [
                    gesture.process(right_hand, timestamp=time.monotonic())
                    for gesture in active_action_gestures
                ]
                if any(result.data.get("released") for result in action_results):
                    right_fist_transition_guard["frames"] = 3
                right_pose_blocks_fist = any(
                    result.active or result.data.get("candidate")
                    for result in action_results
                )

                if gui_open:
                    # The former previous-slot pose has no inventory action;
                    # keep it from falling through to the loose-fist right-click.
                    if right_previous_slot_gesture.matches(right_hand):
                        right_pose_blocks_fist = True
                        right_gesture_label = "THUMB + INDEX"
                        right_action_label = "NO ACTION IN INVENTORY"
                        right_activation = "IGNORED"
                else:
                    pinch_distance = thumb_index_distance(right_hand)
                    pinch_pose = pinch_distance <= right_pinch_gesture.pinch_start_threshold
                    if pinch_pose:
                        right_pinch_transition_guard["frames"] = 3
                    pinch_transition = right_pinch_transition_guard["frames"] > 0
                    if not pinch_pose and pinch_transition:
                        right_pinch_transition_guard["frames"] -= 1
                    right_pose_blocks_fist = right_pose_blocks_fist or pinch_pose or pinch_transition

                if right_fist_transition_guard["frames"] > 0:
                    right_pose_blocks_fist = True
                    right_fist_transition_guard["frames"] -= 1

                labels = {
                    "right.interact": "INTERACT",
                    "right.next_hotbar": "NEXT SLOT",
                    "right.drop_item": "DROP ITEM",
                    "right.previous_hotbar": "PREVIOUS SLOT",
                }
                shown = next(
                    (
                        (gesture, result)
                        for gesture, result in zip(active_action_gestures, action_results)
                        if result.active or result.data.get("candidate")
                    ),
                    None,
                )
                if shown:
                    gesture, result = shown
                    right_gesture_label = labels[gesture.identifier]
                    if gesture.identifier == "right.interact":
                        right_action_label = "QUICK MOVE" if gui_open else "RIGHT CLICK"
                    elif gesture.identifier == "right.next_hotbar":
                        right_action_label = "NEXT GUI SLOT" if gui_open else "NEXT HOTBAR SLOT"
                    elif gesture.identifier == "right.drop_item":
                        right_action_label = "DROP ONE / HOLD FOR STACK"
                    else:
                        right_action_label = "SCROLL PREVIOUS"
                    if result.active:
                        right_activation = "ACTIVE"
                    else:
                        right_activation = (
                            f"ARMING {result.data['candidate_frames']}/"
                            f"{result.data['activate_frames']}"
                        )

                for gesture, result in zip(active_action_gestures, action_results):
                    if result.action:
                        right_action_label = dispatch_right_action(
                            controller,
                            result.action,
                            gui_open,
                        ) or "NO ACTION IN INVENTORY"
                        right_gesture_label = labels[gesture.identifier]
            else:
                if (
                    control_state["enabled"]
                    and right_hand is None
                    and not gui_open
                    and any(
                        gesture.is_active or gesture.has_candidate
                        for gesture in right_action_gestures
                    )
                ):
                    right_fist_transition_guard["frames"] = 3
                for gesture in right_action_gestures:
                    gesture.reset(
                        preserve_cooldown=(
                            control_state["enabled"]
                            and right_hand is None
                            and not gui_open
                        )
                    )

            # 6. Only an open physical left hand controls movement.
            if gui_open:
                # Every GUI uses the same right-hand cursor and pinch drag path.
                controller.set_key_held("w", False)
                controller.set_key_held("shift", False)
                camera_movement_gesture.reset()
                if (
                    control_state["enabled"]
                    and right_hand is not None
                    and not inventory_changed
                ):
                    right_results = {
                        gesture.identifier: gesture.process(
                            right_hand,
                            timestamp=time.monotonic(),
                        )
                        for gesture in (right_pinch_gesture, right_fist_gesture)
                    }
                    pinch_result = right_results[right_pinch_gesture.identifier]
                    fist_result = right_results[right_fist_gesture.identifier]
                    pinch_pose = (
                        pinch_result.active
                        or pinch_result.data.get("pinch_candidate", False)
                    )
                    if pinch_pose:
                        right_pinch_transition_guard["frames"] = 3
                    pinch_transition = right_pinch_transition_guard["frames"] > 0
                    if not pinch_pose and pinch_transition:
                        right_pinch_transition_guard["frames"] -= 1
                    apply_pinch_button_action(controller, pinch_result.action)

                    if pinch_result.active:
                        right_gesture_label = "PINCH DRAG"
                        right_action_label = (
                            "LEFT DOWN"
                            if pinch_result.action == "left_down"
                            else "DRAG / CURSOR MOVE"
                        )
                        right_activation = "ACTIVE"
                        right_fist_gesture.reset()
                        controller.set_velocity(
                            pinch_result.data["vx"],
                            pinch_result.data["vy"],
                        )
                    elif (
                        fist_result.action == "right_click"
                        and not pinch_transition
                        and not right_pose_blocks_fist
                    ):
                        right_gesture_label = "FIST"
                        right_action_label = "RIGHT CLICK"
                        right_activation = "ACTIVE"
                        controller.set_velocity(0.0, 0.0)
                        controller.click("right")
                    else:
                        if pinch_transition or right_pose_blocks_fist:
                            right_fist_gesture.reset()
                        controller.set_velocity(0.0, 0.0)
                    hand_status = "GUI - RIGHT HAND CURSOR"
                    movement = "CURSOR ACTIVE" if pinch_result.active else "STOPPED"
                else:
                    right_pinch_gesture.reset()
                    right_fist_gesture.reset()
                    controller.release_all_buttons()
                    controller.set_velocity(0.0, 0.0)
                    hand_status = (
                        "GUI - CONTROL OFF"
                        if not control_state["enabled"]
                        else "GUI - NO RIGHT HAND"
                    )
                    movement = "STOPPED"

            elif inventory_toggle_gesture.is_active:
                controller.set_key_held("w", False)
                controller.set_key_held("shift", False)
                camera_movement_gesture.reset()
                controller.set_velocity(0.0, 0.0)
                hand_status = "PRAYER POSE - RELEASE TO RESUME"
                movement = "STOPPED"

            elif left_hand is not None:
                # Each registered left-hand gesture processes the same landmarks.
                results = {
                    gesture.identifier: gesture.process(
                        left_hand,
                        timestamp=time.monotonic(),
                    )
                    for gesture in left_gestures
                }
                is_open = results[open_palm_gesture.identifier].active
                is_fist = results[fist_gesture.identifier].active
                jump_result = results[jump_gesture.identifier]
                jump_debug = jump_result.data
                sneak_active = results[sneak_gesture.identifier].active

                if control_state["enabled"] and jump_result.action == "jump":
                    controller.tap_key("space", hold_seconds=0.10)

                if is_open:
                    hand_status = "LEFT HAND - OPEN"
                    intent = results[camera_movement_gesture.identifier]
                    vx, vy = intent.data["vx"], intent.data["vy"]
                    controller.set_key_held("w", False)
                    controller.set_key_held("shift", False)

                    if control_state["enabled"]:
                        controller.set_velocity(vx, vy)
                        movement = "ACTIVE"
                    else:
                        controller.set_velocity(0.0, 0.0)
                        movement = "DISABLED"

                elif (
                    is_fist
                    or jump_debug.get("index_extended")
                    or jump_debug.get("pose_candidate")
                    or jump_result.active
                ):
                    hand_status = (
                        f"LEFT FIST IDX {int(jump_debug.get('index_extended', False))} "
                        f"OTHER {jump_debug.get('other_extended', 0)}"
                    )
                    intent = results[camera_movement_gesture.identifier]
                    vx, vy = intent.data["vx"], intent.data["vy"]

                    if control_state["enabled"]:
                        controller.set_key_held("w", True)
                        controller.set_key_held("shift", sneak_active)
                        controller.set_velocity(vx, vy)
                        if jump_result.action == "jump":
                            movement = "JUMP / FORWARD"
                        elif jump_debug.get("pose_candidate"):
                            movement = (
                                f"JUMP CHECK {jump_debug['candidate_frames']}/3 "
                                f"OTHER {jump_debug['other_extended']}"
                            )
                        else:
                            movement = "SNEAKING" if sneak_active else "FORWARD"
                    else:
                        controller.set_key_held("w", False)
                        controller.set_key_held("shift", False)
                        controller.set_velocity(0.0, 0.0)
                        movement = "DISABLED"
                else:
                    controller.set_key_held("w", False)
                    controller.set_key_held("shift", False)
                    camera_movement_gesture.reset()
                    controller.set_velocity(0.0, 0.0)
                    movement = "STOPPED"

            else:
                controller.set_key_held("w", False)
                controller.set_key_held("shift", False)
                if right_detected:
                    hand_status = "RIGHT HAND - IGNORED"

                for gesture in left_gestures:
                    gesture.reset()
                controller.set_velocity(0.0, 0.0)

            # A right-fist transition right-clicks in gameplay, placing a held block.
            # During the prayer pose, keep the gesture state synchronized but suppress
            # the click so entering or leaving inventory cannot place a block.
            if (
                not gui_open
                and right_hand is not None
                and not right_pose_blocks_fist
            ):
                right_click_result = right_fist_gesture.process(right_hand)
                if (
                    control_state["enabled"]
                    and not inventory_toggle_gesture.is_active
                    and right_click_result.action == "right_click"
                ):
                    controller.click("right")
                    right_gesture_label = "FIST"
                    right_action_label = "RIGHT CLICK"
                    right_activation = "ACTIVE"
            elif not gui_open:
                right_fist_gesture.reset()

            # 7. Draw interface on the same mirrored frame.
            draw_status(
                frame,
                control_state["enabled"],
                hand_status,
                movement,
                right_gesture_label,
                right_action_label,
                right_activation,
            )

            cv2.imshow(
                "Minecraft Motion Controller",
                frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as error:
        print(f"Error: {error}")

    finally:
        if controller is not None:
            controller.close()

        if listener is not None:
            listener.stop()
            listener.join(timeout=1.0)

        if camera is not None:
            camera.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()

        print("Controller stopped.")


if __name__ == "__main__":
    main()
