#!/usr/bin/env python3  # 指定使用系统Python3解释器执行
"""运行在 ROS 2 环境中的 ZMQ 桥接节点"""  # 模块说明
import json  # 用于将字典序列化/反序列化为JSON字符串通过ZMQ传输
import threading  # 用于启动后台线程接收LeRobot发来的动作指令
import time  # 用于记录单调时间戳
import numpy as np  # 用于矩阵和向量计算
import zmq  # 导入ZeroMQ库实现跨进程低延迟通信
from scipy.spatial.transform import Rotation as R  # 导入旋转矩阵与轴角转换工具

import rclpy  # 导入ROS2 Python客户端库
from rclpy.node import Node  # 导入ROS2节点基类
from std_msgs.msg import Bool, Float64MultiArray  # 导入布尔和浮点数组消息类型
from sensor_msgs.msg import JointState  # 导入关节状态消息类型
from uma_msgs.msg import HandleState
from scipy.spatial.transform import Rotation as R, Slerp


def compute_delta_ee(curr_6d, target_6d):  # 计算目标位姿相对当前位姿的6D增量
    """计算 target 相对 curr 的 6D 增量 [dx, dy, dz, drx, dry, drz]"""  # 函数说明
    curr_p, curr_rv = np.array(curr_6d[:3]), np.array(curr_6d[3:6])  # 拆分当前位置和当前轴角
    tgt_p, tgt_rv = np.array(target_6d[:3]), np.array(target_6d[3:6])  # 拆分目标位置和目标轴角
    dp = tgt_p - curr_p  # 计算基座坐标系下的平移增量
    R_delta = R.from_rotvec(tgt_rv).as_matrix() @ R.from_rotvec(curr_rv).as_matrix().T  # 计算增量旋转矩阵 R_tgt * R_curr^T
    dr = R.from_matrix(R_delta).as_rotvec()  # 将增量旋转矩阵转回3维轴角
    return [*dp.tolist(), *dr.tolist()]  # 返回6维增量列表


class UmaLeRobotZmqBridge(Node):  # 定义ROS2桥接节点类
    def __init__(self):  # 构造函数
        super().__init__("uma_lerobot_zmq_bridge")  # 初始化ROS2节点名称

        self.state = {  # 初始化状态缓存字典，集中存放双臂观测与遥操状态
            "left_ee": [0.0] * 6,  # 左臂当前真实末端6D位姿
            "right_ee": [0.0] * 6,  # 右臂当前真实末端6D位姿
            "left_uma_ee": None,  # 左UMA主臂期望末端6D位姿
            "right_uma_ee": None,  # 右UMA主臂期望末端6D位姿
            "left_gripper": 0.0,  # 左臂当前真实夹爪开合度
            "right_gripper": 0.0,  # 右臂当前真实夹爪开合度
            "left_uma_gripper": 0.0,  # 左UMA主臂期望夹爪开合度
            "right_uma_gripper": 0.0,  # 右UMA主臂期望夹爪开合度
            "left_teleop_enable": False,  # 左臂遥操/人工介入使能标志
            "right_teleop_enable": False,  # 右臂遥操/人工介入使能标志
            "left_outside_seq": 0,   # 左臂外侧键触发递增序列号（取消/重录当前回合）
            "right_outside_seq": 0,  # 右臂外侧键触发递增序列号（进入下一回合）
            "timestamp": 0.0,  # 最新一次状态更新的单调时间戳
        }

        # 记录上一次的按键接收计数，用于边沿检测（防止重复触发）
        self._last_key_cnt = {"left": None, "right": None}

        for side in ("left", "right"):  # 循环为左右两侧创建相同的ROS2订阅者
            self.create_subscription(  # 订阅当前真实末端位姿
                Float64MultiArray,  # 消息类型
                f"/lerobot/{side}/curr_ee_pose",  # 话题名
                lambda msg, s=side: self._update(f"{s}_ee", list(msg.data[:6])),  # 回调：更新对应侧末端位姿
                10,  # 队列深度
            )
            self.create_subscription(  # 订阅UMA主臂期望末端位姿
                Float64MultiArray,  # 消息类型
                f"/lerobot/{side}/uma_target_ee_pose",  # 话题名
                lambda msg, s=side: self._update(f"{s}_uma_ee", list(msg.data[:6])),  # 回调：更新UMA目标位姿
                10,  # 队列深度
            )
            self.create_subscription(  # 订阅遥操使能状态（作为HIL-SERL人工介入信号）
                Bool,  # 消息类型
                f"/{side}_teleop_enable",  # 话题名
                lambda msg, s=side: self._update(f"{s}_teleop_enable", bool(msg.data)),  # 回调：更新介入标志
                10,  # 队列深度
            )
            self.create_subscription(  # 订阅机械臂关节反馈以获取夹爪开合度
                JointState,  # 消息类型
                f"/feedback/joint_states_{side}",  # 话题名
                lambda msg, s=side: self._update_gripper(s, msg),  # 回调：提取夹爪位置
                10,  # 队列深度
            )

            self.create_subscription(  # 订阅UMA主臂换算好的目标夹爪宽度
                JointState,  # 消息类型：uma_ros发布的夹爪指令为JointState
                f"/lerobot/{side}/uma_gripper_cmd",  # 对应重映射后的nero_gripper_topic_name话题
                lambda msg, s=side: self._update_uma_gripper(s, msg),  # 回调：给 {side}_uma_gripper 赋值
                10,  # 队列深度
            )

        # 订阅左右 UMA 手柄原始状态话题（默认节点名为 uma_l / uma_r）
        # 左臂外侧键对应 key1 (0x01)，右臂外侧键对应 key2 (0x02)
        self.create_subscription(
            HandleState,
            "/uma_l/handle_state",
            lambda msg: self._on_handle_state("left", msg.key1_receive_count, msg.key1_click_type),
            10,
        )
        self.create_subscription(
            HandleState,
            "/uma_r/handle_state",
            lambda msg: self._on_handle_state("right", msg.key2_receive_count, msg.key2_click_type),
            10,
        )

        self.pub_delta = {  # 创建字典存放左右臂的末端增量发布者
            side: self.create_publisher(  # 创建发布者
                Float64MultiArray, f"/lerobot/{side}/cmd_ee_delta", 10  # 发给teleop_single_arm_node求解IK
            )
            for side in ("left", "right")  # 遍历左右两侧
        }
        self.pub_reset = {  # 创建字典存放左右臂的复位指令发布者
            side: self.create_publisher(Bool, f"/lerobot/{side}/cmd_reset", 1)  # 发给teleop_single_arm_node执行复位
            for side in ("left", "right")  # 遍历左右两侧
        }

        # 在 __init__ 中新增夹爪指令发布者（发给 agx_arm_ctrl 驱动真实夹爪）：
        self.pub_gripper = {  # 存放左右臂夹爪控制发布者
            side: self.create_publisher(  # 创建发布者
                JointState, f"/control/joint_states_{side}", 10  # 发给agx_arm_ctrl原生夹爪控制话题
            )
            for side in ("left", "right")  # 遍历左右两侧
        }

        # 【新增】20Hz -> 200Hz 插值状态缓存
        self.rl_step_dt = 0.05  # SAC 步长 50ms (20Hz)
        self.interp = {
            side: {"start": None, "target": None, "slerp": None, "t0": 0.0}
            for side in ("left", "right")
        }

        ctx = zmq.Context()  # 创建ZMQ上下文
        self.zmq_pub = ctx.socket(zmq.PUB)  # 创建PUB套接字，用于向LeRobot广播状态
        self.zmq_pub.bind("tcp://127.0.0.1:5555")  # 绑定本机5555端口

        self.zmq_sub = ctx.socket(zmq.SUB)  # 创建SUB套接字，用于接收LeRobot发来的动作
        self.zmq_sub.bind("tcp://127.0.0.1:5556")  # 绑定本机5556端口
        self.zmq_sub.setsockopt_string(zmq.SUBSCRIBE, "")  # 订阅所有消息主题
        self.zmq_sub.setsockopt(zmq.CONFLATE, 1)  # 仅保留队列中最新一帧，防止控制延迟堆积

        self.create_timer(0.02, self.publish_state_zmq)  # 创建50Hz(20ms)定时器，定时向LeRobot推送状态
        self.create_timer(0.005, self.interp_pub_loop)     # 【新增】200Hz 细分插值发增量给 IK
        threading.Thread(target=self.recv_cmd_loop, daemon=True).start()  # 启动后台守护线程持续监听动作指令

        self.pub_move_js = {
            side: self.create_publisher(JointState, f"/control/move_js_{side}", 10)
            for side in ("left", "right")
        }

        # 订阅 teleop_single_arm_node 输出的 raw IK 关节角
        for side in ("left", "right"):
            self.create_subscription(
                JointState,
                f"/control/joint_states_{side}_raw",
                lambda msg, s=side: self._forward_raw_ik(s, msg),
                10,
            )

    def _forward_raw_ik(self, side: str, msg: JointState):
        # 仅在 UMA 手柄遥操未激活时（LeRobot 推理/回零接管阶段），将 IK 结果转发给底层驱动
        if not self.state["left_teleop_enable"] and not self.state["right_teleop_enable"]:
            self.pub_move_js[side].publish(msg)

    def _update(self, key, val):  # 通用状态更新辅助方法
        self.state[key] = val  # 写入最新值
        self.state["timestamp"] = time.monotonic()  # 刷新单调时间戳

    def _update_gripper(self, side, msg: JointState):  # 提取夹爪开合度
        if len(msg.position) >= 7:  # Piper X前6维为关节，第7维(索引6)为夹爪
            self.state[f"{side}_gripper"] = float(msg.position[6])  # 更新对应侧夹爪状态

    def _update_uma_gripper(self, side, msg: JointState):  # 提取UMA手柄扳机对应的目标夹爪宽度
        if len(msg.position) > 0:  # 确保位置数组非空
            self.state[f"{side}_uma_gripper"] = float(msg.position[-1])  # 取夹爪目标值（通常为唯一元素或最后一维）

            # 【新增】遥操激活时，直接透传给 agx_arm_ctrl 驱动控制真实夹爪
            if self.state[f"{side}_teleop_enable"]:
                self.pub_gripper[side].publish(msg)

    def _on_handle_state(self, side: str, recv_count: int, click_type: int):
        """检测外侧按键边沿触发（click_type: 1=单击, 2=双击, 3=长按）"""
        last_cnt = self._last_key_cnt[side]
        if last_cnt is None:
            # 首次收到消息只同步计数器，避免节点刚启动时误触发
            self._last_key_cnt[side] = recv_count
            return

        if recv_count != last_cnt:
            self._last_key_cnt[side] = recv_count
            # 默认设置为单击 (click_type == 1) 触发；如需双击触发请改为 click_type == 2
            if click_type == 1:
                seq_key = f"{side}_outside_seq"
                self.state[seq_key] += 1
                self.state["timestamp"] = time.monotonic()
                action_desc = "取消/重录当前回合" if side == "left" else "进入下一回合"
                self.get_logger().info(
                    f"[{side.upper()} 外侧键单击] 触发: {action_desc} (seq={self.state[seq_key]})"
                )

    def publish_state_zmq(self):  # 定时打包并通过ZMQ发送状态给LeRobot
        left_uma_abs = (
            self.state["left_uma_ee"]
            if (self.state["left_teleop_enable"] and self.state["left_uma_ee"] is not None)
            else self.state["left_ee"]
        )
        right_uma_abs = (
            self.state["right_uma_ee"]
            if (self.state["right_teleop_enable"] and self.state["right_uma_ee"] is not None)
            else self.state["right_ee"]
        )
        payload = {  # 组装发送给LeRobot的JSON数据结构
            "obs_ee": self.state["left_ee"] + [self.state["left_gripper"]]  # 左臂6D位姿+1D夹爪
                      + self.state["right_ee"] + [self.state["right_gripper"]],  # 右臂6D位姿+1D夹爪，共14维
            "uma_abs": left_uma_abs + [self.state["left_uma_gripper"]]  # 左臂6D增量+1D夹爪
                         + right_uma_abs + [self.state["right_uma_gripper"]],  # 右臂6D增量+1D夹爪，共14维
            "is_intervention": self.state["left_teleop_enable"] or self.state["right_teleop_enable"],  # 任一侧使能即视为人工介入
            "left_outside_seq": self.state["left_outside_seq"],    # 新增
            "right_outside_seq": self.state["right_outside_seq"],  # 新增
            "ts": self.state["timestamp"],  # 附带时间戳
        }
        self.get_logger().info(json.dumps(payload), throttle_duration_sec=1.0)
        self.zmq_pub.send_string(json.dumps(payload))  # 序列化为JSON字符串并广播

    def recv_cmd_loop(self):  # 后台线程：持续接收LeRobot发来的控制指令
        while rclpy.ok():  # 只要ROS2未关闭就持续循环
            try:  # 捕获解析或通信异常，防止线程崩溃
                cmd = json.loads(self.zmq_sub.recv_string())  # 阻塞接收并解析JSON指令
                if cmd.get("reset", False):  # 如果收到复位标志
                    for side in ("left", "right"):  # 遍历左右双臂
                        self.interp[side]["target"] = None  # 复位时清空插值目标
                        self.pub_reset[side].publish(Bool(data=True))  # 发布复位指令
                    continue  # 跳过本次动作下发，进入下一轮接收

                # 【新增安全门控】如果 UMA 遥操正在激活，说明当前由 UMA_Control 原生接管，忽略 LeRobot 下发的动作
                if self.state["left_teleop_enable"] or self.state["right_teleop_enable"]:
                    for side in ("left", "right"):
                        self.interp[side]["target"] = None  # 清空插值目标，防止 LeRobot 的动作干扰遥操
                    continue

                action = cmd["action"]  # 取出14维动作数组（左7维 + 右7维）
                now = time.monotonic()
                
                for side, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
                    dp = np.array(action[sl][:3], dtype=float)
                    dr = np.array(action[sl][3:6], dtype=float)

                    # 【新增死区判断】若平移增量 < 0.05mm 且旋转增量 < 0.0005rad（约0.03度）
                    # 直接清空插值目标，让 200Hz 定时器停止发增量，由底层伺服维持当前关节角锁定
                    if np.linalg.norm(dp) < 5e-5 and np.linalg.norm(dr) < 5e-4:
                        self.interp[side]["target"] = None
                        continue

                    # 以当前真实末端位姿为起点，计算 50ms 后的目标绝对位姿
                    curr = self.state[f"{side}_ee"]
                    start_p, start_r = np.array(curr[:3]), R.from_rotvec(curr[3:6])
                    target_p = start_p + dp
                    target_r = R.from_rotvec(dr) * start_r

                    self.interp[side] = {
                        "start": start_p,
                        "target": target_p,
                        "slerp": Slerp([0.0, 1.0], R.from_matrix([start_r.as_matrix(), target_r.as_matrix()])),
                        "t0": now,
                    }
                    
                for side, idx in (("left", 6), ("right", 13)):  # 左臂夹爪在索引6，右臂夹爪在索引13
                    g_msg = JointState()  # 实例化JointState消息
                    g_msg.name = ["gripper"]  # 填写夹爪关节名
                    g_msg.position = [float(action[idx])]  # 填入LeRobot输出的夹爪目标宽度[0.0, 0.07]
                    self.pub_gripper[side].publish(g_msg)  # 发布给agx_arm_ctrl执行夹爪开合
            except Exception as e:  # 捕获异常
                self.get_logger().warning(f"ZMQ recv error: {e}")  # 打印警告日志

    def interp_pub_loop(self):
        """200Hz 定时器：将 50ms 的目标轨迹细分，计算相对当前实际位姿的微增量发给 IK"""
        if self.state["left_teleop_enable"] or self.state["right_teleop_enable"]:
            return

        now = time.monotonic()
        for side in ("left", "right"):
            it = self.interp[side]
            if it["target"] is None:
                continue

            # 进度限制在 [0, 1]，超时 50ms 自动停在终点，防止推理卡顿时飞车
            alpha = min(max((now - it["t0"]) / self.rl_step_dt, 0.0), 1.0)
            des_p = (1.0 - alpha) * it["start"] + alpha * it["target"]
            des_rv = it["slerp"]([alpha]).as_rotvec()[0]
            des_6d = [*des_p.tolist(), *des_rv.tolist()]

            # 计算期望插值点相对当前真实位姿的 6D 增量（自带闭环位置纠偏）
            delta_6d = compute_delta_ee(self.state[f"{side}_ee"], des_6d)

            msg = Float64MultiArray()
            msg.data = delta_6d
            self.pub_delta[side].publish(msg)


def main():  # 脚本入口函数
    rclpy.init()  # 初始化ROS2客户端
    node = UmaLeRobotZmqBridge()  # 实例化桥接节点
    rclpy.spin(node)  # 进入事件循环处理ROS2回调与定时器
    node.destroy_node()  # 销毁节点释放资源
    rclpy.shutdown()  # 关闭ROS2


if __name__ == "__main__":  # 直接运行脚本时执行
    main()  # 调用主函数