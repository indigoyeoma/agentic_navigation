"""Shared ROS node lifecycle; imports remain optional for the core library."""


def run_node(factory, args=None):
    """Create the node, spin until interrupted, then clean up exactly once.

    ``ros2 launch`` forwards SIGINT to its children on shutdown, and a terminal
    Ctrl-C delivers another one to the whole process group, so a node usually
    receives the signal twice. The second one must not interrupt
    ``destroy_node`` (threads joining, devices closing), so once cleanup has
    started further SIGINT/SIGTERM are ignored.
    """
    import signal

    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    try:
        node = factory()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
