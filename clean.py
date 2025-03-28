import rclpy
from rclpy.node import Node
import numpy as np
import random
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
import tf2_ros
from visualization_msgs.msg import Marker  # Marker를 임포트 추가
from geometry_msgs.msg import Point

class CleaningRobot(Node):
    def __init__(self):
        super().__init__('cleaning_robot')

        # 맵 데이터 구독
        self.subscription = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, 10
        )

        # 청소된 맵 퍼블리셔 (RViz에서 확인)
        self.cleaned_map_pub = self.create_publisher(OccupancyGrid, '/map_cleaned', 10)

        # Nav2 액션 클라이언트 (로봇 이동)
        self.nav_client = ActionClient(self, NavigateToPose, '/navigate_to_pose')

        # TF 버퍼 & 리스너 (로봇 위치 변환)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # 로봇 이동 경로 마커 퍼블리셔 (RViz에 표시)
        self.marker_pub = self.create_publisher(Marker, '/robot_path_marker', 10)

        # 맵, 모드
        self.map_data = None
        self.map_info = None
        self.current_cleaning_mode = "user_select"  # 처음엔 사용자 선택 모드
        self.robot_position = None  # 로봇 현재 위치
        self.trail_points = []  # 로봇의 이동 경로를 저장할 리스트
        self.robot_radius = 0.5  # 로봇의 반경 (단위: 미터)

        # 목표 좌표 (사용자 선택 후 자동으로 청소 시작)
        self.selected_target = None

    # ---------------------------
    # 1. 맵 콜백
    # ---------------------------
    def map_callback(self, msg):
        """맵 데이터 수신 후 청소할 지역 탐색 & (초기) 사용자 선택 or (이후) 자동 이동"""
        self.get_logger().info("📡 맵 데이터를 수신했습니다.")

        self.map_data = np.array(msg.data).reshape((msg.info.height, msg.info.width))
        self.map_info = msg.info

        # 로봇 현재 위치 가져오기 (TF 변환 실패 시 기본값)
        robot_x, robot_y = self.get_robot_position()

        # 로봇 위치를 청소된 지역(50)으로 표시
        self.map_data[robot_y, robot_x] = 50
        self.publish_cleaned_map()

        # 아직 청소 안 된 곳(벽 근처 제외) 찾기
        cleaning_targets = self.find_cleaning_targets()
        if not cleaning_targets:
            self.get_logger().info("✅ 모든 지역이 청소되었습니다. 로봇이 대기합니다. 💤")
            return

        self.get_logger().info(f"🔍 청소할 지역 {len(cleaning_targets)}개 찾음")

        # 현재 모드가 user_select면 → 무작위 3개 후보 + 사용자 입력
        if self.current_cleaning_mode == "user_select" and not self.selected_target:
            random_targets = self.select_random_cleaning_targets(cleaning_targets)
            self.get_logger().info(f"🎯 랜덤으로 3개의 목표 선택: {random_targets}")

            # 사용자에게 목표 선택을 받음
            self.selected_target = self.user_select_target(random_targets)
            if self.selected_target:
                self.get_logger().info(f"🚀 선택된 좌표로 이동: {self.selected_target}")
                self.send_goal_to_nav2(self.selected_target)
                # 목표 도달 후 "selected"에서 "auto" 모드로 전환
                self.current_cleaning_mode = "auto"

        # auto 모드로 전환된 후에는 자동으로 청소할 지역으로 이동
        elif self.current_cleaning_mode == "auto":
            cleaning_targets = self.find_cleaning_targets()
            if cleaning_targets:
                new_goal = self.select_best_cleaning_target(cleaning_targets)
                if new_goal:
                    self.get_logger().info(f"🧹 새로운 청소 목표(가까운 곳): {new_goal}")
                    self.send_goal_to_nav2(new_goal)
                else:
                    self.get_logger().info("✅ 더 이상 청소할 곳이 없습니다. 종료!")
                    rclpy.shutdown()

    # ---------------------------
    # 2. TF로 로봇 위치 얻기
    # ---------------------------
    def get_robot_position(self):
        """로봇의 현재 위치를 TF 프레임(map->base_link)을 통해 가져오기"""
        try:
            transform = self.tf_buffer.lookup_transform(
                'map', 'base_link',
                rclpy.time.Time(),
                rclpy.duration.Duration(seconds=1.0)
            )
            x = (transform.transform.translation.x - self.map_info.origin.position.x) / self.map_info.resolution
            y = (transform.transform.translation.y - self.map_info.origin.position.y) / self.map_info.resolution
            return int(x), int(y)
        except Exception as e:
            self.get_logger().warn(f"⚠️ TF 변환 실패: {e}. 기본값 사용.")
            return 10, 10

    # ---------------------------
    # 3. 벽 근처인지 확인
    # ---------------------------
    def is_near_obstacle(self, x, y, safe_distance=15):
        """(x, y)가 벽(100)과 safe_distance 이하로 가까운지 확인"""
        height, width = self.map_data.shape
        for dy in range(-safe_distance, safe_distance+1):
            for dx in range(-safe_distance, safe_distance+1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    if self.map_data[ny, nx] == 100:  # 벽
                        return True
        return False

    # ---------------------------
    # 4. 청소 대상 찾기
    # ---------------------------
    def find_cleaning_targets(self):
        """벽 근처를 제외한, 청소 안 된 지역(0)들을 찾는다."""
        targets = []
        height, width = self.map_data.shape
        for y in range(height):
            for x in range(width):
                if self.map_data[y, x] == 0:
                    # 벽 근처인지 확인
                    if not self.is_near_obstacle(x, y, safe_distance=2):
                        targets.append((x, y))
        return targets

    # ---------------------------
    # 5. 무작위 3개 후보
    # ---------------------------
    def select_random_cleaning_targets(self, targets, num_samples=3):
        """무작위로 3개 청소할 곳 골라준다"""
        if len(targets) < num_samples:
            return targets
        return random.sample(targets, num_samples)

    # ---------------------------
    # 6. 사용자에게 3개 후보 중 하나 입력받기
    # ---------------------------
    def user_select_target(self, targets):
        """3개 후보 중 하나를 사용자 입력으로 선택"""
        if not targets:
            self.get_logger().info("❌ 선택할 목표가 없습니다.")
            return None

        self.get_logger().info("📌 무작위로 선택된 청소 목표 좌표:")
        for i, (x, y) in enumerate(targets):
            self.get_logger().info(f"{i+1}. 좌표 ({x}, {y})")

        while True:
            try:
                choice = int(input("이동할 좌표 번호를 선택하세요 (1~3): "))
                if 1 <= choice <= len(targets):
                    return targets[choice - 1]
                else:
                    print("🚨 유효한 번호를 입력하세요 (1~3).")
            except ValueError:
                print("🚨 숫자를 입력하세요.")

    # ---------------------------
    # 7. Nav2 액션으로 목표 전송
    # ---------------------------
    def send_goal_to_nav2(self, goal):
        """Nav2 이동 목표 전송"""
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.pose.position.x = goal[0] * self.map_info.resolution + self.map_info.origin.position.x
        goal_msg.pose.pose.position.y = goal[1] * self.map_info.resolution + self.map_info.origin.position.y
        goal_msg.pose.pose.orientation.w = 1.0

        self.nav_client.wait_for_server()
        future = self.nav_client.send_goal_async(goal_msg)
        future.add_done_callback(self.goal_response_callback)

    # ---------------------------
    # 8. 목표 도착 시 콜백
    # ---------------------------
    def goal_response_callback(self, future):
        """Nav2 액션 서버로부터 목표 수락/이동 완료 등을 처리"""
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.get_logger().warn("🚨 Nav2가 목표를 거부했습니다!")
            return

        self.get_logger().info("🚀 Nav2가 목표를 수락했습니다. 이동 시작!")

        # 이동 완료 시점을 result_future로 받음
        result_future = goal_handle.get_result_async()

        def result_callback(res_future):
            result = res_future.result()
            if result.status == 4:  # SUCCEEDED
                self.get_logger().info("✅ 목표 도착! 이동 완료.")
                
                # "far_auto" 모드에서 가장 먼 목표로 계속 이동
                if self.current_cleaning_mode == "far_auto":
                    cleaning_targets = self.find_cleaning_targets()
                    if cleaning_targets:
                        new_goal = self.select_best_cleaning_target(cleaning_targets, mode="furthest")  # 가장 먼 목표 선택
                        if new_goal:
                            self.get_logger().info(f"🧹 새로운 청소 목표(멀리 있는 곳): {new_goal}")
                            self.send_goal_to_nav2(new_goal)
                        else:
                            self.get_logger().info("✅ 더 이상 청소할 곳이 없습니다. 종료!")
                            rclpy.shutdown()
                    
            else:
                self.get_logger().warn(f"⚠️ Nav2 목표 실패! 상태 코드: {result.status}")

        result_future.add_done_callback(result_callback)


    # ---------------------------
    # 9. 가장 가까운 청소 대상 찾기
    # ---------------------------
    def select_best_cleaning_target(self, targets):
        """로봇 위치와 가장 멀리 있는 청소 구역 선택"""
        robot_x, robot_y = self.get_robot_position()
        best = None
        best_dist = -float('inf')  # 가장 먼 목표를 찾기 위해 초기값을 매우 작은 값으로 설정
        for (tx, ty) in targets:
            dist = np.hypot(robot_x - tx, robot_y - ty)  # 로봇과 목표 간의 거리 계산
            if dist > best_dist:  # 가장 먼 목표를 선택
                best_dist = dist
                best = (tx, ty)
        return best

    # def select_best_cleaning_target(self, targets):
    #     """로봇 위치와 가장 가까운 청소 구역 선택"""
    #     robot_x, robot_y = self.get_robot_position()
    #     best = None
    #     best_dist = float('inf')
    #     for (tx, ty) in targets:
    #         dist = np.hypot(robot_x - tx, robot_y - ty)
    #         if dist < best_dist:
    #             best_dist = dist
    #             best = (tx, ty)
    #     return best

    # ---------------------------
    # 10. 청소 맵 퍼블리시
    # ---------------------------
    def publish_cleaned_map(self):
        """업데이트된 청소 맵(/map_cleaned)을 RViz에서 확인할 수 있도록 퍼블리시"""
        cleaned_map_msg = OccupancyGrid()
        cleaned_map_msg.header.stamp = self.get_clock().now().to_msg()
        cleaned_map_msg.header.frame_id = 'map'
        cleaned_map_msg.info = self.map_info

        # 청소된 부분(50)을 유지
        processed_map = np.copy(self.map_data)
        processed_map[processed_map == 50] = 50

        cleaned_map_msg.data = processed_map.flatten().tolist()
        self.cleaned_map_pub.publish(cleaned_map_msg)
    

    # ---------------------------
    # 11. 로봇 경로를 표시하는 Marker 퍼블리시
    # ---------------------------
    def publish_robot_path_marker(self):
        """로봇이 이동한 경로를 Marker로 퍼블리시"""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "robot_path"
        marker.id = 0
        marker.type = Marker.SPHERE_LIST  # 원으로 경로 표시
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        self.robot_radius = 0.35  # 로봇의 실제 크기 (단위: 미터)
        marker.scale.x = self.robot_radius * 3
        marker.scale.y = self.robot_radius * 3
        marker.scale.z = 0.1  # 높이는 작게

        # 경로를 따라 마커를 추가
        for point in self.trail_points:
            p = point
            marker.points.append(Point(p[0], p[1], 0))  # Z는 0으로 고정

        # 마커 색상 설정
        marker.color.a = 0.5  # 투명도
        marker.color.r = 0.0  # 빨강
        marker.color.g = 0.0  # 초록
        marker.color.b = 1.0  # 파랑

        # 마커 퍼블리시
        self.marker_pub.publish(marker)
# -----------------------------
# main
# -----------------------------
def main(args=None):
    rclpy.init(args=args)
    node = CleaningRobot()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
