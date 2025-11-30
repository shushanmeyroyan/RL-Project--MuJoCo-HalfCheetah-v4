import mujoco
import numpy as np
import matplotlib.pyplot as plt
import time
from mujoco.viewer import launch_passive

# ---------------- Reward Overlay ----------------
class RewardOverlay:
    def __init__(self, max_steps=200):
        self.rewards = []
        self.max_steps = max_steps
        self.fig, self.ax = plt.subplots(figsize=(8,2))
        plt.ion()
        self.fig.show()
        self.fig.canvas.draw()

    def add_reward(self, reward):
        self.rewards.append(reward)
        if len(self.rewards) > self.max_steps:
            self.rewards.pop(0)
        self.update_plot()

    def update_plot(self):
        self.ax.clear()
        self.ax.bar(range(len(self.rewards)), self.rewards, color='lime', alpha=0.7)
        self.ax.set_ylim(-1, 10)
        self.ax.set_axis_off()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

# ---------------- Main ----------------
def main():
    # Load camo XML
    model = mujoco.MjModel.from_xml_path("assets/HalfCheetah_camo.xml")
    data = mujoco.MjData(model)
    
    # Launch passive viewer
    v = launch_passive(model, data)#, title="Camo HalfCheetah")
    
    overlay = RewardOverlay()
    n_steps = 500

    for step in range(n_steps):
        # Sample random actions
        data.ctrl[:] = np.random.uniform(-1, 1, size=data.ctrl.shape)
        
        # Step simulation
        mujoco.mj_step(model, data)
        
        # Update reward overlay (use forward velocity as proxy reward)
        reward = data.qvel[0]  # x velocity
        overlay.add_reward(reward)
        
        # Render in viewer
        v.sync()

        # Slow down for visualization
        time.sleep(0.01)

    print("Camo HalfCheetah finished!")
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()
