
import time
import cv2

from pathlib import Path
from pynput import keyboard

from vision.camera import Camera
from vision.hand_detector import HandDetector
from control.minecraft_controller import MinecraftController
from gestures.catalog import create_default_catalog


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "hand_landmarker.task"
)


def draw_status(frame, control_enabled, hand_status, movement):
    height, width = frame.shape[:2]

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (width - 10, 125),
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
        "F8: Toggle control | ESC: Exit",
        (width - 300, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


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
    inventory_toggle_gesture = gesture_catalog.get("common.inventory_toggle")

    control_state = {"enabled": False}
    inventory_state = {"open": False}
    running = {"value": True}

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

                if not control_state["enabled"]:
                    controller.release_all_keys()

                if not control_state["enabled"] and inventory_state["open"]:
                    controller.tap_key("e")
                    inventory_state["open"] = False

                print(
                    "Mouse control:",
                    "ON" if control_state["enabled"] else "OFF",
                )

            elif key == keyboard.Key.esc:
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
        print("ESC: Exit")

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
                controller.set_key_held("w", False)
                controller.set_key_held("shift", False)
                camera_movement_gesture.reset()
                right_pinch_gesture.reset()
                right_fist_gesture.reset()
                controller.set_velocity(0.0, 0.0)

            # 6. Only an open physical left hand controls movement.
            if inventory_state["open"]:
                # Inventory mode reserves mouse movement and clicks for the right hand.
                controller.set_key_held("w", False)
                controller.set_key_held("shift", False)
                camera_movement_gesture.reset()
                if right_hand is not None and not inventory_changed:
                    right_results = {
                        gesture.identifier: gesture.process(
                            right_hand,
                            timestamp=time.monotonic(),
                        )
                        for gesture in right_gestures
                    }
                    pinch_result = right_results[right_pinch_gesture.identifier]
                    fist_result = right_results[right_fist_gesture.identifier]
                    if control_state["enabled"]:
                        if pinch_result.active:
                            right_fist_gesture.reset()
                            controller.set_velocity(
                                pinch_result.data["vx"],
                                pinch_result.data["vy"],
                            )
                            if pinch_result.action == "left_click":
                                controller.click("left")
                        elif fist_result.action == "right_click":
                            controller.set_velocity(0.0, 0.0)
                            controller.click("right")
                        else:
                            controller.set_velocity(0.0, 0.0)
                    hand_status = "INVENTORY - RIGHT HAND CURSOR"
                    movement = "CURSOR ACTIVE" if pinch_result.active else "STOPPED"
                else:
                    for gesture in right_gestures:
                        gesture.reset()
                    controller.set_velocity(0.0, 0.0)
                    hand_status = "INVENTORY - NO RIGHT HAND"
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
            if not inventory_state["open"] and right_hand is not None:
                right_click_result = right_fist_gesture.process(right_hand)
                if (
                    control_state["enabled"]
                    and not inventory_toggle_gesture.is_active
                    and right_click_result.action == "right_click"
                ):
                    controller.click("right")
            elif not inventory_state["open"]:
                right_fist_gesture.reset()

            # 7. Draw interface on the same mirrored frame.
            draw_status(
                frame,
                control_state["enabled"],
                hand_status,
                movement,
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
