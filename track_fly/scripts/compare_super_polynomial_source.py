#!/usr/bin/env python3
"""Compare Python polynomial evaluation to a separately built pinned SUPER.

Compiles a diagnostic harness against the external static library, starts no
ROS node, and does not install a runtime dependency into this repository.
"""
import argparse
from pathlib import Path
import random
import shlex
import subprocess
import tempfile

from track_fly.super_polynomial import PiecewisePolynomial


REVISION = '2ad3419c127a617c6d7df6925e81a14175a9c096'
HARNESS = r'''
#include <iomanip>
#include <iostream>
#include <data_structure/base/trajectory.h>
int main() {
  int pieces, samples;
  if(!(std::cin >> pieces >> samples)) return 1;
  geometry_utils::Trajectory trajectory;
  for(int i=0; i<pieces; ++i) {
    double duration;
    Eigen::Matrix<double,3,8> coefficients;
    std::cin >> duration;
    for(int row=0; row<3; ++row)
      for(int col=0; col<8; ++col) std::cin >> coefficients(row,col);
    trajectory.emplace_back(duration, coefficients);
  }
  std::cout << std::setprecision(17);
  for(int i=0; i<samples; ++i) {
    double elapsed; std::cin >> elapsed;
    std::cout << trajectory.getPos(elapsed).transpose() << ' '
      << trajectory.getVel(elapsed).transpose() << ' '
      << trajectory.getAcc(elapsed).transpose() << ' '
      << trajectory.getJer(elapsed).transpose() << '\n';
  }
  return std::cin.fail() ? 2 : 0;
}
'''


def compare(source):
    source = source.resolve(strict=True)
    actual = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != REVISION:
        raise ValueError('source revision differs from inspected SUPER contract')
    build = source / 'build/super_planner'
    flags = (build / 'CMakeFiles/super.dir/flags.make').read_text()
    includes = next(line.split('=', 1)[1] for line in flags.splitlines() if line.startswith('CXX_INCLUDES ='))
    library = build / 'libsuper.a'
    if not library.is_file():
        raise ValueError('build the pinned SUPER static library before comparing')
    rng = random.Random(7182)
    durations = (.7, 1.3, .8)
    matrices = [[[rng.uniform(-.5, .5) for _ in range(8)] for _ in range(3)] for _ in durations]
    curves = tuple(PiecewisePolynomial(durations, tuple(tuple(m[axis]) for m in matrices))
                   for axis in range(3))
    times = [0., .1, .35, .7, .700001, 1.2, 2., 2.000001, 2.4, sum(durations)]
    rows = [f'{len(durations)} {len(times)}']
    for duration, matrix in zip(durations, matrices):
        rows.append(' '.join(map(repr, [duration, *(c for row in matrix for c in row)])))
    rows.extend(map(repr, times))
    with tempfile.TemporaryDirectory(prefix='track-fly-polynomial-') as directory:
        directory = Path(directory)
        cpp, binary = directory / 'compare.cpp', directory / 'compare'
        cpp.write_text(HARNESS)
        command = ['c++', '-std=c++17', '-DUSE_ROS2', '-fopenmp', *shlex.split(includes),
                   str(cpp), str(library), '-o', str(binary)]
        subprocess.run(command, check=True, timeout=120)
        output = subprocess.check_output([str(binary)], input='\n'.join(rows)+'\n', text=True, timeout=10)
    lines = output.strip().splitlines()
    if len(lines) != len(times):
        raise ValueError('unexpected number of source evaluation rows')
    maximum_error = 0.
    for elapsed, line in zip(times, lines):
        source_values = list(map(float, line.split()))
        expected = [curve.evaluate(elapsed, derivative) for derivative in range(4) for curve in curves]
        if len(source_values) != len(expected):
            raise ValueError('unexpected number of source state values')
        maximum_error = max(maximum_error, *(abs(a-b) for a, b in zip(source_values, expected)))
    if maximum_error > 1e-9:
        raise ValueError(f'Python and pinned C++ evaluation differ: {maximum_error}')
    return {'samples': len(times), 'scalar_comparisons': len(times)*12,
            'maximum_absolute_error': maximum_error, 'source_revision': actual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--super-source', type=Path, required=True)
    args = parser.parse_args()
    print(compare(args.super_source))


if __name__ == '__main__':
    main()
