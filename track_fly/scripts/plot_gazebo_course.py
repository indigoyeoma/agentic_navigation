#!/usr/bin/env python3
"""Plot configured Gazebo scene geometry and the scripted person waypoints."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from gazebo_courses import configure_course


ROOT = Path(__file__).resolve().parents[1]


def pose_xy(element):
    values = [float(value) for value in element.text.split()]
    return values[0], values[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course', default='spacious', choices=('crossing', 'corridor', 'spacious'))
    parser.add_argument('--standoff-m', type=float, default=5.)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/recordings/gazebo_spiral_route.png')
    args = parser.parse_args()

    tree = ET.parse(ROOT / 'gazebo/worlds/person_follow.sdf')
    configure_course(tree, args.course, standoff_m=args.standoff_m)
    world = tree.getroot().find('world')
    trajectory = world.find("actor[@name='person']/script/trajectory")
    positions = [pose_xy(waypoint.find('pose')) for waypoint in trajectory.findall('waypoint')]
    # Consecutive identical positions represent a hold or in-place turn.
    route = [positions[0]]
    for point in positions[1:]:
        if point != route[-1]:
            route.append(point)
    drone = pose_xy(world.find("include[name='track_fly_drone']/pose"))
    drone_model = ET.parse(ROOT / 'gazebo/models/track_fly_drone/model.sdf')
    drone_radius = float(drone_model.find(".//collision[@name='swept_envelope']/geometry/cylinder/radius").text)

    fig, ax = plt.subplots(figsize=(13.5, 7.5), layout='constrained')
    ax.set_facecolor('#f5f8fb')
    pillar_centers = []
    for pillar in world.findall("model[@name='pillar_course']/link"):
        center = pose_xy(pillar.find('pose'))
        pillar_centers.append(center)
        radius = float(pillar.find('collision/geometry/cylinder/radius').text)
        ax.add_patch(Circle(center, radius, facecolor='#334155', edgecolor='white', linewidth=.7, zorder=3))
    xs, ys = zip(*route)
    ax.plot(xs, ys, color='#ed6c35', linewidth=2.5, zorder=2)
    for (x0, y0), (x1, y1) in zip(route, route[1:]):
        dx, dy = x1-x0, y1-y0
        ax.annotate('', xy=(x0+.58*dx, y0+.58*dy), xytext=(x0+.42*dx, y0+.42*dy),
                    arrowprops={'arrowstyle': '-|>', 'color': '#d54e17', 'lw': 2, 'mutation_scale': 15}, zorder=4)
    ax.scatter(*route[0], s=80, c='#13985a', edgecolors='white', linewidths=1.2, zorder=5)
    ax.annotate('PERSON START', route[0], xytext=(8, 14), textcoords='offset points',
                ha='left', color='#087343', fontsize=10, fontweight='bold')
    ax.scatter(*route[-1], s=100, marker='*', c='#d54e17', edgecolors='white', linewidths=.7, zorder=5)
    ax.annotate('CENTER', route[-1], xytext=(9, 10), textcoords='offset points',
                color='#ba4214', fontsize=10, fontweight='bold')
    ax.add_patch(Circle(drone, drone_radius, facecolor='#2474b5', edgecolor='white', linewidth=1, zorder=5))
    ax.annotate('DRONE START', drone, xytext=(0, -20), textcoords='offset points',
                ha='center', color='#15588d', fontsize=10, fontweight='bold')
    ax.legend(handles=[
        Line2D([], [], color='#ed6c35', lw=2.5, label='Person waypoint path and direction'),
        Line2D([], [], marker='o', color='none', markerfacecolor='#334155', markeredgecolor='#334155', label='Pillar collision footprint'),
        Line2D([], [], marker='o', color='none', markerfacecolor='#2474b5', markeredgecolor='#2474b5', label=f'Drone collision envelope (radius {drone_radius:g} m)'),
    ], loc='upper left', frameon=True, fontsize=9)
    ax.set_title('Gazebo person route through the wider, irregular pillar course'
                 if args.course == 'spacious' else 'Gazebo person route through the pillar course',
                 fontsize=17, fontweight='bold', loc='left')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_aspect('equal', adjustable='box')
    all_x = [*xs, drone[0], *(p[0] for p in pillar_centers)]
    all_y = [*ys, drone[1], *(p[1] for p in pillar_centers)]
    ax.set_xlim(min(all_x)-2, max(all_x)+2)
    ax.set_ylim(min(all_y)-2, max(all_y)+2)
    ax.grid(color='#d4dfe7', linestyle=':', linewidth=.8)
    fig.text(.99, .005, 'Scene geometry and scripted waypoints; not a recorded flight path.',
             ha='right', va='bottom', color='#526477', fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170, facecolor='white')
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
