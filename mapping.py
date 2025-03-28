import rclpy
from rclpy.node import Node
import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
import tf2_ros
import time

class FrontierExplorer(Node):
    def __init__(self):
        super().__init__('frontier_explorer')

        # 맵 데이터 구독
        self.subscription = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            10)

        # Nav2 액션 클라이언트 설정 (NavigateToPose 사용)
        self.nav_client = ActionClient(self, NavigateToPose, '/navigate_to_pose')

        # TF 버퍼 & 리스너 (로봇 위치 변환)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.map_data = None
        self.start_position = None  # 탐색 시작 위치 저장
        self.last_frontier_time = time.time()  # 마지막으로 프론티어를 찾은 시간

    # def save_start_position(self, map_info):
    #     """최초 탐색 시작 시 로봇의 위치를 `map` 프레임 기준으로 저장"""
    #     self.start_position = (0,0)

    # 피드백 받아서 수정한 부분
    def save_start_position(self, odom_info):
         """최초 탐색 시작 시 로봇의 위치를 `odom` 프레임 기준으로 저장"""
         try:
             self.start_position = (odom_info.pose.pose.position.x, odom_info.pose.pose.position.y)
         except AttributeError:
             self.get_logger().warn("🚨 odom 정보가 올바르지 않습니다. 기본값 (0,0)으로 설정합니다.")
             self.start_position = (0, 0)
        
         self.get_logger().info(f"🚀 시작 위치 저장: {self.start_position}")


    def map_callback(self, msg):
        """맵 데이터 수신 후 프론티어 탐색 및 종료 조건 확인"""
        self.map_data = np.array(msg.data).reshape((msg.info.height, msg.info.width))
        
        # 최초 탐색 시작 시 현재 로봇 위치 저장
        if self.start_position is None:
            self.save_start_position(msg.info)
            self.get_logger().info(f"📍 시작 위치 저장: {self.start_position}")

        frontiers = self.find_frontiers()

        if not frontiers:
            # 🔴 종료 조건 1: 프론티어가 더 이상 없음
            self.get_logger().info("✅ 모든 영역이 탐색되었습니다. 탐사 종료!")
            self.return_to_start(msg.info)  # 탐색 완료 후 시작 위치로 복귀
            rclpy.shutdown()
            return

        # 🔴 종료 조건 2: 일정 시간 동안 새로운 프론티어가 없으면 종료 (예: 30초)
        if time.time() - self.last_frontier_time > 30:
            self.get_logger().info("⏳ 일정 시간 동안 새로운 프론티어가 없어 탐사 종료.")
            self.return_to_start(msg.info)  # 탐색 완료 후 시작 위치로 복귀
            rclpy.shutdown()
            return

        # 새로운 프론티어가 있으면 마지막 탐사 시간을 업데이트
        self.last_frontier_time = time.time()

        # 가장 좋은 프론티어를 선택해서 이동 명령 전송
        goal = self.select_best_frontier(frontiers, msg.info)
        self.send_goal_to_nav2(goal, msg.info)

    
    # def return_to_start(self, map_info):
    #     """탐색 종료 후 시작 위치로 복귀"""
    #     if self.start_position is None:
    #         self.get_logger().warn("🚨 시작 위치가 설정되지 않았습니다!")
    #         return

    #     goal_position = (0,0)
    #     self.send_goal_to_nav2(goal_position, map_info, return_to_start=True)
    #     self.get_logger().info("🔄 시작 위치")

    # 피드백 받아 수정한 부분
    def return_to_start(self, map_info):
         """탐색 종료 후 시작 위치로 복귀"""
         if self.start_position is None:
             self.get_logger().warn("🚨 시작 위치가 설정되지 않았습니다!")
             return

         goal_position = self.start_position  # 저장된 odom 좌표로 복귀
         self.send_goal_to_nav2(goal_position, map_info, return_to_start=True)
         self.get_logger().info(f"🔄 시작 위치로 복귀: {goal_position}")



    def find_frontiers(self):
        """프론티어(탐색 가능한 경계)를 찾되, 장애물과 너무 가까운 곳은 제외"""
        frontiers = []
        height, width = self.map_data.shape

        for y in range(height):
            for x in range(width):
                if self.map_data[y, x] == -1:  # 미탐사 영역
                    if any(self.map_data[ny, nx] == 0  # 탐색된 공간과 접촉하는지 확인
                           for nx, ny in self.get_neighbors(x, y, width, height)):
                        
                        # 🚨 장애물(100)과 너무 가까운 경우 제외
                        if self.is_near_obstacle(x, y, width, height):
                            continue  # 장애물과 가까운 프론티어는 제외

                        frontiers.append((x, y))

        return frontiers

    def is_near_obstacle(self, x, y, width, height, safe_distance=2):
        """프론티어가 장애물(100)과 가까운지 확인하는 함수"""
        for dy in range(-safe_distance, safe_distance + 1):
            for dx in range(-safe_distance, safe_distance + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    if self.map_data[ny, nx] == 100:  # 장애물 근처
                        return True  # 장애물과 너무 가까운 경우
        return False  # 충분히 안전한 거리 유지

    def get_neighbors(self, x, y, width, height):
        """8방향 이웃 좌표 반환"""
        neighbors = [
            (x-1, y), (x+1, y), (x, y-1), (x, y+1),
            (x-1, y-1), (x-1, y+1), (x+1, y-1), (x+1, y+1)
        ]
        return [(nx, ny) for nx, ny in neighbors if 0 <= nx < width and 0 <= ny < height]

    def select_best_frontier(self, frontiers, map_info):
        """탐사 효율을 고려하여 최적의 프론티어 선택"""
        robot_x, robot_y = self.get_robot_position(map_info)

        scored_frontiers = []
        for f in frontiers:
            x, y = f

            # 1️⃣ 미탐사 바퀴 개수 계산
            unexplored_count = sum(
                1 for nx, ny in self.get_neighbors(x, y, self.map_data.shape[1], self.map_data.shape[0])
                if self.map_data[ny, nx] == -1
            )

            # 2️⃣ 주변 이동 가능 공간 개수 계산
            open_space_count = sum(
                1 for nx, ny in self.get_neighbors(x, y, self.map_data.shape[1], self.map_data.shape[0])
                if self.map_data[ny, nx] == 0
            )

            # 3️⃣ 거리 계산
            distance = np.linalg.norm(np.array(f) - np.array((robot_x, robot_y)))

            # 4️⃣ 점수 계산 (미탐사 가중치 ↑, 이동 가능 공간 가중치 ↓)
            score = (-unexplored_count * 15) + (-open_space_count * 5) + (distance * 1)  
            scored_frontiers.append((score, f))

        # 점수가 가장 낮은(탐사 효율이 좋은) 프론티어 선택
        best_frontier = min(scored_frontiers, key=lambda x: x[0])[1]
        return best_frontier
    
    def get_robot_position(self, map_info):
        """로봇의 현재 위치를 `map` 기준으로 가져오기"""
        try:
            transform = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            x = (transform.transform.translation.x - map_info.origin.position.x) / map_info.resolution
            y = (transform.transform.translation.y - map_info.origin.position.y) / map_info.resolution

            self.get_logger().info(f"🔍 현재 로봇 위치 (map 기준): ({x}, {y})")  # 확인용 로그 추가
            return int(x), int(y)
        except:
            self.get_logger().warn("⚠️ TF 변환 실패. 기본값 유지.")
            return self.start_position if self.start_position else (0, 0)


    def send_goal_to_nav2(self, goal, map_info, return_to_start=False):
        """프론티어 좌표를 Nav2 목표로 변환 후 이동 명령 전송"""
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.pose.position.x = goal[0] * map_info.resolution + map_info.origin.position.x
        goal_msg.pose.pose.position.y = goal[1] * map_info.resolution + map_info.origin.position.y
        goal_msg.pose.pose.orientation.w = 1.0

        # Nav2 액션 실행
        self.nav_client.wait_for_server()
        send_goal_future = self.nav_client.send_goal_async(goal_msg)
        self.get_logger().info(f"🚀 목표 전송: {goal_msg.pose.pose.position.x}, {goal_msg.pose.pose.position.y}")

        # 🟢 목표 도착 여부 확인
        def goal_response_callback(future):
            goal_handle = future.result()
            if not goal_handle.accepted:
                self.get_logger().warn("❌ 목표가 거부됨!")
                return
            self.get_logger().info("✅ 목표가 수락됨! 이동 시작.")

            # 목표가 완료될 때까지 대기
            result_future = goal_handle.get_result_async()
            result_future.add_done_callback(lambda future: self.goal_reached_callback(future, map_info, return_to_start))

        send_goal_future.add_done_callback(goal_response_callback)

    def goal_reached_callback(self, future, map_info, return_to_start):
        """목표 도착 후 처리 (필요하면 시작 위치로 복귀)"""
        result = future.result()
        if result and result.result:
            self.get_logger().info("🏁 목표 도착 완료!")
            if return_to_start:
                self.return_to_start(map_info)  # 시작 위치로 복귀
        else:
            self.get_logger().warn("⚠️ 목표 도착 실패 또는 중단됨!")

def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
