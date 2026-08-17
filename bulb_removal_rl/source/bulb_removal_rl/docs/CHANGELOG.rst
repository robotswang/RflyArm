Changelog
---------

Unreleased
~~~~~~~~~~

Changed
^^^^^^^

* Removed the RL-side override of the bulb solver iteration counts. The bulb
  now inherits the rigid-body properties
  ``solverPositionIterationCount=8`` and
  ``solverVelocityIterationCount=0`` from ``target_bulb.usd``.

0.1.0 (2026-08-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created an initial template for building an extension or project based on Isaac Lab
