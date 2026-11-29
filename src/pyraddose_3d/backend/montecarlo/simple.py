"""RADDOSE-3D's simple Monte Carlo, ``Subprogram MONTECARLO``.

Photons cross the crystal, and the surrounding if there is one; those that
interact free a photoelectron or a Compton electron, or scatter elastically
and are counted. Each electron is followed by its elastic scattering and its
stopping power until it stops or leaves (:mod:`.transport`). The atom a
photoelectron leaves behind in the crystal relaxes where it is: its binding
energy is deposited there, less the energy of a fluorescence photon if it
emits one.

Every run is simulated at once, in batches of photons, and tallied by run:
the runs share one generator, whose draws are independent whichever run
they fall to. ``processDose`` then turns each run's tallies into the rows of
``outputMC.CSV`` and ``outputXFEL.CSV``.

The photons and electrons are NumPy arrays, or tensors on a torch device,
as the generator's draws are (:mod:`.ops`); the tallies are processed as
NumPy arrays either way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from pyraddose_3d.backend.beam import KEV_TO_JOULES
from pyraddose_3d.backend.geometry import Mesh, triangle_planes
from pyraddose_3d.backend.montecarlo import tables
from pyraddose_3d.backend.montecarlo.geometry import (
    Placement,
    entry_depth,
    inside,
    voxel_indices,
)
from pyraddose_3d.backend.montecarlo.gos_transport import (
    Clock,
    GOSMedium,
    gos_medium,
    track_gos,
)
from pyraddose_3d.backend.montecarlo.material import stopping_power
from pyraddose_3d.backend.montecarlo.ops import (
    float64_by_default,
    fusing,
    namespace,
    on,
    random_namespace,
    to_numpy,
)
from pyraddose_3d.backend.montecarlo.photons import (
    OUTER_SHELL,
    BeamShape,
    PhotonCoefficients,
    beam_positions,
    choose,
    compton_electrons,
    ionised_shells,
    photoelectron_directions,
    photon_coefficients,
    shell_cdfs,
    shells,
    stacked_shells,
)
from pyraddose_3d.backend.montecarlo.transport import Media, track
from pyraddose_3d.backend.montecarlo.xfel import (
    Pulse,
    TimedSink,
    pulse_timing,
    xfel_runs,
)

if TYPE_CHECKING:
    from pyraddose_3d.backend.composition import Composition
    from pyraddose_3d.backend.microed import ElectronMaterial

__all__ = ["SimpleRun", "SimpleSetup", "Surrounding", "simulate_simple"]

#: Photons per batch.
_BATCH = 250_000
#: Bytes a photon takes at most on a GPU, in a batch of millions: measured,
#: 360 for case 140 to 1,310 for case 152's cylinder in a surrounding.
_BYTES_PER_PHOTON = 1024
#: A material's photon coefficients at every energy of a pink beam are
#: computed once, not every batch, if they take no more than this, bytes.
_SPECTRUM_BYTES = 2**30
#: GOS electrons followed together, at most: more once a batch is added.
_TRACKED = 200_000

_SPEED_OF_LIGHT = 299792458.0

#: The elements RADDOSE-3D relaxes: those with relaxation tables. Phosphorus
#: joined them in #48.
_RELAXING = (6, 7, 8, 11, 12, 14, 15, 16, 17, 19, 20, 25, 26, 27, 28, 29, 30, 33, 34)


@dataclass(frozen=True)
class Surrounding:
    """The medium around the crystal: ``CalcSurrounding``.

    Attributes
    ----------
    composition : Composition
        Its contents, in a cell the size of the crystal's unit cell.
    density : float
        g/cm^3.
    material : ElectronMaterial
        The same, for the electron physics.
    thickness_um : tuple[float, float, float]
        ``SurroundingThickness``: how far it extends in x, y and z. Each is
        capped at the most energetic photon's energy over the surrounding's
        stopping power at it; 0 takes that cap.
    """

    composition: Composition
    density: float
    material: ElectronMaterial
    thickness_um: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SimpleSetup:
    """Everything a simple Monte Carlo run reads.

    Attributes
    ----------
    mesh : Mesh
        The crystal, um, with its P and L angles applied.
    pixels_per_micron : float
        Its voxel resolution.
    composition : Composition
        The unit cell's contents.
    density : float
        g/cm^3.
    material : ElectronMaterial
        The same, for the electron physics.
    beam : BeamShape
        The beam's profile and aperture.
    photon_energy : float
        keV: the beam's, or a pink beam's mean.
    flux : float
        Photons per second.
    exposure : float
        The wedge's exposure time, s.
    start_angle, end_angle : float
        The wedge's angles, radians.
    angular_resolution : float
        Radians, as ``Wedge`` keeps it.
    start_offset : tuple[float, float, float]
        The wedge's start position, um.
    translation_per_radian : tuple[float, float, float]
        um per radian of rotation.
    photons : int
        ``SimPhotons``: photons per run.
    runs : int
        ``Runs``.
    rotated_polarisation : bool
        Whether the goniometer and the polarisation are at right angles.
    energies : numpy.ndarray | None
        A pink beam's energy for each photon of a run, keV, in the order the
        photons are simulated; ``None`` for one energy.
    surrounding : Surrounding | None
        The medium around the crystal, if any.
    gos : bool
        ``Subprogram GOS``: electrons in the GOS model, with secondaries and
        full relaxation (:mod:`.gos_transport`), rather than by stopping
        power alone.
    xfel : bool
        ``Subprogram XFEL``: the GOS model, followed in time through one
        pulse (:mod:`.xfel`).
    pulse_energy : float
        The XFEL pulse's energy, mJ.
    pulse_window : float | None
        A Gaussian XFEL pulse's window, in FWHMs of the pulse, whose FWHM is
        then ``exposure``; ``None`` for a top-hat pulse.
    """

    mesh: Mesh
    pixels_per_micron: float
    composition: Composition
    density: float
    material: ElectronMaterial
    beam: BeamShape
    photon_energy: float
    flux: float
    exposure: float
    start_angle: float
    end_angle: float
    angular_resolution: float
    start_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    translation_per_radian: tuple[float, float, float] = (0.0, 0.0, 0.0)
    photons: int = 1_000_000
    runs: int = 1
    rotated_polarisation: bool = False
    energies: np.ndarray | None = None
    surrounding: Surrounding | None = None
    gos: bool = False
    xfel: bool = False
    pulse_energy: float = 0.0
    pulse_window: float | None = None


@dataclass
class SimpleRun:
    """One run: a row of ``outputMC.CSV`` and one of ``outputXFEL.CSV``.

    Attributes
    ----------
    rd3d_adwc, rd3d_ader : float
        RADDOSE-3D-style dose -- the energy of every absorbed photon and
        Compton electron, left where it was freed -- over the whole crystal
        and over its exposed region, MGy.
    mc_adwc, mc_ader : float
        The Monte Carlo's dose, the same two ways, MGy.
    elastic : float
        Elastically scattered photons, scaled to the real photon count:
        ``numEl``.
    xfel_adwc, xfel_ader : float
        ``outputXFEL.CSV``'s doses: GOS mode's, or in simple mode the Monte
        Carlo's own, MGy.
    diffraction_efficiency : float
        ``numEl`` over ``xfel_ader``.
    ions_per_atom, ions_per_non_h_atom : float
        Ionisations per atom, and per atom other than hydrogen, in the
        exposed region.
    resolved_no_cut, dwd_coarse, dwd : float
        ``vResolvedNoCut``, ``DWDcoarse`` and ``DWD``.
    resolved_no_cut_exposed : float
        ``vResolvedNoCut`` over the exposed region, MGy: what GOS mode
        prints as its exposed region's dose.
    gos : bool
        Whether the run was in the GOS model.
    xfel : bool
        Whether it was the XFEL subprogram's.
    printed_ions_per_atom : float
        The XFEL subprogram's printed ionisations per atom in the exposed
        region: as ``ions_per_atom``, but unrounded.
    ions_per_element : dict[int, float]
        ``outputIonsPerAtom.CSV``: ionisations per atom in the exposed
        region, for each element ionised, by atomic number.
    diagnostics : dict[str, float]
        Electrons followed and the passes it took.
    """

    rd3d_adwc: float = 0.0
    rd3d_ader: float = 0.0
    mc_adwc: float = 0.0
    mc_ader: float = 0.0
    elastic: float = 0.0
    xfel_adwc: float = 0.0
    xfel_ader: float = 0.0
    diffraction_efficiency: float = 0.0
    ions_per_atom: float = 0.0
    ions_per_non_h_atom: float = 0.0
    resolved_no_cut: float = 0.0
    dwd_coarse: float = 0.0
    dwd: float = 0.0
    resolved_no_cut_exposed: float = 0.0
    gos: bool = False
    xfel: bool = False
    printed_ions_per_atom: float = 0.0
    ions_per_element: dict[int, float] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)


class _Tallies:
    """What the runs accumulate: keV and counts, by run and voxel."""

    def __init__(self, runs: int, voxels: int, elements: int, xp: Any = np) -> None:
        zeros = xp.zeros
        self.dose = zeros(runs * voxels)  # doseSimple
        self.resolved = zeros(runs * voxels)  # voxelEnergyvResolved
        # In the XFEL subprogram, its part from before each voxel's cutoff.
        self.resolved_cut = zeros(runs * voxels)
        self.voxel_elastic = zeros(runs * voxels)  # voxelElastic
        self.raddose = zeros(runs)
        self.raddose_compton = zeros(runs)
        self.elastic = zeros(runs)
        self.ionisations = zeros(runs)
        self.element_ions = zeros((runs, elements))
        self.element_ions_exposed = zeros((runs, elements))
        self.electrons = zeros(runs)
        self.passes = 0

    def to_numpy(self) -> _Tallies:
        """These tallies, as NumPy arrays."""
        for name, value in vars(self).items():
            setattr(self, name, to_numpy(value))
        return self


@dataclass
class _Grid:
    """The voxel grid, and where points fall in it."""

    minimum: np.ndarray
    size: tuple[int, int, int]
    pixels_per_micron: float

    def __post_init__(self) -> None:
        #: The last voxel's indices, which ``flat`` clamps to.
        self.last = np.asarray(self.size) - 1

    @property
    def voxels(self) -> int:
        """How many."""
        return self.size[0] * self.size[1] * self.size[2]

    def flat(
        self, points: np.ndarray, placement: Placement, run: np.ndarray
    ) -> np.ndarray:
        """``convertToPixelCoordinates``, as an index into run-by-voxel tallies."""
        xp = namespace(points)
        ijk = voxel_indices(points, placement, self.minimum, self.pixels_per_micron)
        ijk = xp.minimum(ijk, on(xp, self.last))
        nx, ny, nz = self.size
        return ((run * nx + ijk[:, 0]) * ny + ijk[:, 1]) * nz + ijk[:, 2]


def _grid(setup: SimpleSetup) -> _Grid:
    """``getMaxPixelCoordinates``."""
    vertices = np.asarray(setup.mesh.vertices)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    nx, ny, nz = (
        math.floor((high[i] - low[i]) * setup.pixels_per_micron + 0.5) + 1
        for i in range(3)
    )
    return _Grid(low, (nx, ny, nz), setup.pixels_per_micron)


@dataclass(frozen=True)
class _Owned:
    """Electron deposits, each electron knowing its photon's placement and run."""

    grid: _Grid
    tallies: _Tallies
    placement: Placement
    run: np.ndarray

    def __call__(
        self, points: np.ndarray, which: np.ndarray, energy: np.ndarray, starting: bool
    ) -> None:
        """Deposit for the electrons ``which``."""
        xp = namespace(energy)
        flat = self.grid.flat(points, self.placement.take(which), self.run[which])
        xp.add.at(self.tallies.dose, flat, energy)
        if starting:
            xp.add.at(self.tallies.resolved, flat, energy)


@dataclass
class _GOSSink:
    """Where GOS electrons leave energy and ions, by the photon they began with."""

    grid: _Grid
    tallies: _Tallies
    placement: Placement
    run: np.ndarray
    beam: BeamShape

    def _flat(self, points: np.ndarray, owner: np.ndarray) -> np.ndarray:
        return self.grid.flat(points, self.placement.take(owner), self.run[owner])

    def dose(self, points: np.ndarray, owner: np.ndarray, energy: np.ndarray) -> None:
        """``doseSimple``."""
        if len(owner):
            namespace(energy).add.at(
                self.tallies.dose, self._flat(points, owner), energy
            )

    def resolved(
        self,
        points: np.ndarray,
        owner: np.ndarray,
        energy: np.ndarray,
        time: np.ndarray,
    ) -> None:
        """``voxelEnergyvResolved``."""
        if len(owner):
            namespace(energy).add.at(
                self.tallies.resolved, self._flat(points, owner), energy
            )

    def ionise(
        self,
        points: np.ndarray,
        owner: np.ndarray,
        element: np.ndarray,
        count: np.ndarray,
        time: np.ndarray,
    ) -> None:
        """``addIonisation``: an element of -1 counts in the total alone."""
        if not len(owner):
            return
        xp = namespace(count)
        run = self.run[owner]
        xp.add.at(self.tallies.ionisations, run, count)
        known = element >= 0
        exposed = xp.flatnonzero(known & self.beam.exposes(points[:, 0], points[:, 1]))
        known = xp.flatnonzero(known)
        xp.add.at(self.tallies.element_ions, (run[known], element[known]), count[known])
        xp.add.at(
            self.tallies.element_ions_exposed,
            (run[exposed], element[exposed]),
            count[exposed],
        )


class _GOSQueue:
    """GOS electrons gathered over batches of photons, to be followed together.

    A pass costs about as much for a few electrons as for many, and few of a
    batch's photons free one, so they are followed up to ``_TRACKED`` at a
    time rather than batch by batch. Each photon that freed one becomes a
    record, which owns its electron and its vacancy: its run, how the
    crystal stood for it, and its surrounding.
    """

    def __init__(
        self,
        crystal: GOSMedium,
        surrounding: GOSMedium | None,
        pulse: Pulse | None = None,
    ) -> None:
        self.crystal = crystal
        self.surrounding = surrounding
        self.pulse = pulse
        self._clear()

    def _clear(self) -> None:
        self.records = 0
        self.electrons = 0
        self.parts: dict[str, list[np.ndarray]] = {}

    def _put(self, **arrays: np.ndarray) -> None:
        for name, array in arrays.items():
            self.parts.setdefault(name, []).append(array)

    def _get(self, name: str) -> np.ndarray:
        parts = self.parts[name]
        return namespace(*parts).concatenate(parts)

    def add(
        self,
        starts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]],
        vacancies: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        run: np.ndarray,
        placement: Placement,
        box: np.ndarray,
        time: np.ndarray,
    ) -> None:
        """A batch's electrons and vacancies, owned by its photons.

        ``time`` is when each photon interacted, fs.
        """
        xp = namespace(run)
        owner = xp.concatenate([s[0] for s in starts])
        photons = xp.unique(owner)

        def record(of: np.ndarray) -> np.ndarray:
            return self.records + xp.searchsorted(photons, of)

        self._put(
            run=run[photons],
            angle=placement.angle[photons],
            offset=placement.offset[photons],
            box=box[photons],
            time=time[photons],
            owner=record(owner),
            points=xp.concatenate([s[1] for s in starts]),
            directions=xp.concatenate([s[2] for s in starts]),
            energies=xp.concatenate([s[3] for s in starts]),
            outside=xp.concatenate([xp.full(len(s[0]), s[4]) for s in starts]),
        )
        for points, of, element, shell in vacancies:
            self._put(
                vacancy_points=points,
                vacancy_owner=record(of),
                vacancy_element=element,
                vacancy_shell=shell,
            )
        self.records += len(photons)
        self.electrons += len(owner)

    def follow(
        self,
        rng: np.random.Generator,
        setup: SimpleSetup,
        grid: _Grid,
        tallies: _Tallies,
        boxes: list[Mesh],
    ) -> None:
        """Follow every electron gathered, and start again."""
        if not self.electrons:
            return
        run = self._get("run")
        placement = Placement(self._get("angle"), self._get("offset"))
        owner = self._get("owner")
        vacancies = (
            tuple(
                self._get(name)
                for name in (
                    "vacancy_points",
                    "vacancy_owner",
                    "vacancy_element",
                    "vacancy_shell",
                )
            )
            if "vacancy_owner" in self.parts
            else None
        )
        pulse = self.pulse
        sink: _GOSSink | TimedSink = (
            _GOSSink(grid, tallies, placement, run, setup.beam)
            if pulse is None
            else TimedSink(grid, tallies, placement, run, setup.beam, pulse)
        )
        passes = track_gos(
            rng,
            self.crystal,
            self.surrounding,
            setup.mesh,
            boxes,
            placement,
            sink,
            self._get("points"),
            self._get("directions"),
            self._get("energies"),
            owner,
            namespace(owner).ones(len(owner), dtype=bool),
            self._get("outside"),
            self._get("box")[owner],
            vacancies,
            self._get("time"),
            Clock(pulse.last) if pulse is not None else None,
        )
        tallies.passes = max(tallies.passes, passes)
        self._clear()


def _placements(setup: SimpleSetup, index: np.ndarray) -> Placement:
    """How the crystal stands for each photon: its place in its run.

    ``MC.photonAngle``: a still at its start angle, a rotation from its start
    to its end, as RADDOSE-3D has it since #48.
    """
    xp = namespace(index)
    start, end = setup.start_angle, setup.end_angle
    if setup.xfel or abs(start - end) < setup.angular_resolution:
        # An XFEL pulse lasts femtoseconds: a still at the wedge's start.
        angle = xp.full(len(index), start)
    else:
        angle = start + ((index / setup.photons) * (end - start))
    # "convert to 0-2pi", truncating towards zero as Java's cast does.
    times_over = xp.trunc(angle / (2 * math.pi))
    angle = angle - (times_over * 2 * math.pi)
    rate = xp.array(setup.translation_per_radian)
    offset = (
        xp.array(setup.start_offset)[None, :] + rate[None, :] * (angle - start)[:, None]
    )
    return Placement(angle, offset)


def _box(mesh: Mesh, thickness_nm: tuple[float, float, float]) -> Mesh:
    """``setupSurroundingVolume``: the crystal's mesh, scaled about its centre.

    About the centre of its bounding box, so that it extends each axis's
    thickness on either side: a cuboid's box, a cylinder's or sphere's
    shell as thick all round, around the crystal wherever it is. As
    RADDOSE-3D has it since #49.
    """
    vertices = np.asarray(mesh.vertices, dtype=float)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    centre, half = (low + high) / 2, (high - low) / 2
    scale = (half + np.array(thickness_nm) / 1000) / half
    return Mesh(centre + (vertices - centre) * scale, mesh.triangles)


def _thickness(
    setup: SimpleSetup, surrounding: Surrounding
) -> tuple[float, float, float]:
    """``capSurroundingThickness``: each axis's thickness, nm.

    As asked, but no more than a photoelectron of the most energetic photon
    could travel in the surrounding, E over its stopping power at E; that,
    where none is asked. Once for the run, as RADDOSE-3D has it since #49.
    """
    energies = [setup.photon_energy] if setup.energies is None else setup.energies
    highest = float(np.max(energies))
    reach = highest / float(
        stopping_power(surrounding.material, np.array([highest]))[0]
    )
    asked = [t * 1000 for t in surrounding.thickness_um]
    capped = [t if 0 < t <= reach else reach for t in asked]
    return (capped[0], capped[1], capped[2])


def _relaxation(
    z: np.ndarray,
    shell: np.ndarray,
    binding: np.ndarray,
    yields: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """``produceAugerElectron`` in simple mode: the energy left at the atom.

    Returns what goes to the Monte Carlo's dose, and what also to the XFEL
    tallies: the binding energy, where the element or shell does not relax.
    Where it does, the binding energy, less a fluorescence photon's energy
    if the draw says it fluoresces, by a transition drawn from the
    fluorescence table, as RADDOSE-3D draws it since #48. An outer shell
    leaves nothing.
    """
    xp = namespace(binding)
    known = shell != OUTER_SHELL
    left = xp.where(known, binding, 0.0)
    eligible = (
        xp.isin(z, _RELAXING)
        & known
        & (
            (shell == 0)
            | ((shell < 2) & (z == 11))
            | ((shell < 3) & (z == 12))
            | ((shell < 4) & (z <= 20) & (z > 12))
            | ((shell < 7) & (z >= 25) & (z < 31))
            | ((shell < 9) & (z > 32) & (z < 35))
        )
    )
    resolved = xp.where(~eligible & known, binding, 0.0)
    chosen = xp.flatnonzero(eligible)
    if len(chosen):
        fluoresces = ~(rng.random(len(chosen)) > yields[chosen])
        light = chosen[fluoresces]
        # A draw per photon, in order: rng.random(n) gives what n calls of
        # rng.random() would.
        uniform = rng.random(len(light))
        table = on(xp, tables.packed_fluorescence())
        above = table.cumulative[z[light], shell[light]] > uniform[:, None]
        index = xp.where(xp.any(above, axis=1), xp.argmax(above, axis=1), 0)
        left[light] = binding[light] - table.energy_kev[z[light], shell[light], index]
    return left, resolved


@dataclass
class _Absorbed:
    """Photoelectric absorptions in one medium."""

    owner: np.ndarray
    points: np.ndarray
    direction: np.ndarray
    energy: np.ndarray
    element: np.ndarray
    shell: np.ndarray
    binding: np.ndarray


def _photoabsorb(
    rng: np.random.Generator,
    setup: SimpleSetup,
    composition: Composition,
    cdf: np.ndarray,
    energy: np.ndarray,
    owner: np.ndarray,
    points: np.ndarray,
) -> _Absorbed:
    """``producePhotoElectron``: the element, the shell, the electron."""
    xp = random_namespace(rng)
    elements = tuple(e.atomic_number for e in composition.elements)
    z_of = xp.asarray(elements, dtype=xp.int64)
    table = on(xp, stacked_shells(elements))
    element = choose(cdf, rng.random(len(owner)))
    u = rng.random(len(owner))
    cdf = shell_cdfs(
        z_of[element], table.edges[element], table.ionisation[element], energy
    )
    shell = ionised_shells(cdf, u)
    binding = xp.where(
        shell != OUTER_SHELL, table.binding[element, xp.maximum(shell, 0)], 0.0
    )
    direction = photoelectron_directions(rng, shell == 0, setup.rotated_polarisation)
    return _Absorbed(
        owner, points, direction, energy - binding, element, shell, binding
    )


def in_random_order(
    photons: int,
    run: np.ndarray,
    in_run: np.ndarray,
    orders: dict[int, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Each photon's place among a run's energies, each run in its own order.

    Parameters
    ----------
    photons : int
        Photons in a run: one energy each, as sampled, ascending.
    run, in_run : numpy.ndarray
        Each photon's run, and its place in it.
    orders : dict[int, numpy.ndarray]
        Each run's order, drawn when a batch first reaches the run; runs
        before it, which no later batch reaches, are dropped.
    rng : numpy.random.Generator
        The random numbers.

    Returns
    -------
    numpy.ndarray
        Each photon's energy's index among them.
    """
    xp = namespace(run)
    out = xp.empty(len(run), dtype=xp.int64)
    for r in xp.unique(run).tolist():
        if r not in orders:
            for done in [k for k in orders if k < r]:
                del orders[done]
            orders[r] = rng.permutation(photons)
        mine = run == r
        out[mine] = orders[r][in_run[mine]]
    return out


class _Spectrum:
    """A material's photon coefficients at the beam's energies.

    Computed once for them all when they take no more than
    :data:`_SPECTRUM_BYTES`, as a monochromatic beam's always do; for a
    larger pink beam's, for each batch's photons.
    """

    def __init__(
        self, composition: Composition, energies: np.ndarray, xp: Any = np
    ) -> None:
        self.composition = composition
        self.energies = energies
        self.xp = xp
        size = len(energies) * (3 + 2 * len(composition.elements)) * 8
        self.all: PhotonCoefficients | None = (
            on(xp, photon_coefficients(composition, energies), keep=False)
            if size <= _SPECTRUM_BYTES
            else None
        )

    def take(self, index: np.ndarray) -> PhotonCoefficients:
        """The coefficients at the energies ``index`` picks out."""
        if self.all is not None:
            return self.all.take(index)
        coefficients: PhotonCoefficients = on(
            self.xp,
            photon_coefficients(self.composition, self.energies[to_numpy(index)]),
            keep=False,
        )
        return coefficients


def photons_per_batch(rng: Any, xp: Any) -> int:
    """250,000 photons a batch, or on a GPU as many as its memory holds.

    A pass of the electrons costs a GPU about as much for a few as for many:
    case 140's 14 million photons took it 93 s in batches of 250,000, and
    2.3 s in one. A quarter of the GPU's memory is used, at
    :data:`_BYTES_PER_PHOTON`: its total memory, not what is free, so that a
    seed repeats a run on the same model of GPU. NumPy's draws mirrored on a
    device keep NumPy's batches, so as to follow NumPy's run.
    """
    if not getattr(rng, "fills_device", False) or xp.device.type != "cuda":
        return _BATCH
    memory = int(xp.torch.cuda.get_device_properties(xp.device).total_memory)
    return max(_BATCH, memory // 4 // _BYTES_PER_PHOTON // _BATCH * _BATCH)


def simulate_simple(setup: SimpleSetup, rng: np.random.Generator) -> list[SimpleRun]:
    """Run ``Runs`` simple Monte Carlo runs.

    Parameters
    ----------
    setup : SimpleSetup
        The experiment.
    rng : numpy.random.Generator or TorchRandom
        The random numbers: NumPy's, or torch's on a device, where the
        photons and electrons then are too.

    Returns
    -------
    list[SimpleRun]
        One per run.
    """
    xp = random_namespace(rng)
    with float64_by_default(xp), fusing(rng, xp):
        return _simulate(setup, rng, xp)


def _simulate(setup: SimpleSetup, rng: np.random.Generator, xp: Any) -> list[SimpleRun]:
    runs, photons = setup.runs, setup.photons
    grid = _grid(setup)
    elements = setup.composition.elements
    z_of = xp.asarray([e.atomic_number for e in elements], dtype=xp.int64)
    yield_of = xp.asarray(
        np.stack([shells(int(e.atomic_number)).fluorescence_yield for e in elements])
    )
    tallies = _Tallies(runs, grid.voxels, len(elements), xp)
    vertices = np.asarray(setup.mesh.vertices)
    reach = float(np.max(np.linalg.norm(vertices[:, None] - vertices[None], axis=-1)))
    surrounding = setup.surrounding
    box_meshes: list[Mesh] = []
    if surrounding is not None:
        box_meshes.append(_box(setup.mesh, _thickness(setup, surrounding)))
    media = Media(
        setup.material,
        setup.mesh,
        surrounding.material if surrounding is not None else None,
        box_meshes,
    )
    pulse = on(xp, pulse_timing(setup, grid.size[2])) if setup.xfel else None
    gos = None
    if setup.gos:
        highest = (
            setup.photon_energy
            if setup.energies is None
            else float(np.max(setup.energies))
        )
        gos = _GOSQueue(
            on(xp, gos_medium(setup.material, highest)),
            on(xp, gos_medium(surrounding.material, highest))
            if surrounding is not None
            else None,
            pulse,
        )

    spectrum = np.asarray(
        [setup.photon_energy] if setup.energies is None else setup.energies,
        dtype=float,
    )
    crystal_spectrum = _Spectrum(setup.composition, spectrum, xp)
    surrounding_spectrum = (
        _Spectrum(surrounding.composition, spectrum, xp)
        if surrounding is not None
        else None
    )
    spectrum = xp.asarray(spectrum)

    total = runs * photons
    # An XFEL pulse's pink photons come in no order of energy: a photon's place
    # in the run is its time in the pulse. Each run's are shuffled, as
    # RADDOSE-3D shuffles each run's.
    orders: dict[int, np.ndarray] | None = (
        {} if setup.xfel and setup.energies is not None else None
    )
    batch = photons_per_batch(rng, xp)
    for first in range(0, total, batch):
        index = xp.arange(first, min(first + batch, total))
        run = index // photons
        in_run = index % photons
        placement = _placements(setup, in_run)
        n = len(index)
        # Each photon's place in the spectrum.
        if setup.energies is None:
            line = xp.zeros(n, dtype=xp.int64)
        elif orders is not None:
            line = in_random_order(len(spectrum), run, in_run, orders, rng)
        else:
            line = in_run
        energy = spectrum[line]
        crystal = crystal_spectrum.take(line)
        surrounding_coefficients = (
            surrounding_spectrum.take(line)
            if surrounding_spectrum is not None
            else None
        )
        x, y = beam_positions(rng, setup.beam, n)
        front = entry_depth(setup.mesh, x, y, placement)

        # Each interaction: (photons, points, in the surrounding?).
        found: list[tuple[np.ndarray, np.ndarray, bool]] = []
        box = xp.zeros(n, dtype=xp.int64)
        if surrounding is None:
            travel = -crystal.total_mean_free_path_nm * xp.log(rng.random(n))
            candidate = xp.flatnonzero(~xp.isnan(front) & (travel <= reach * 1000))
            points = xp.stack(
                [x[candidate], y[candidate], front[candidate] + travel[candidate]],
                axis=1,
            )
            hit = inside(setup.mesh, points, placement.take(candidate))
            found.append((candidate[hit], points[hit], False))
        else:
            assert surrounding_coefficients is not None
            paths = _through_surrounding(
                rng, setup, crystal, surrounding_coefficients, x, y, front, box,
                box_meshes, placement, reach,
            )  # fmt: skip
            found.extend(paths)

        # In the XFEL subprogram, when each photon interacts.
        time = xp.zeros(n)
        timed = None
        if pulse is not None:
            slot = pulse.slots(in_run, photons)
            for owner, points, _ in found:
                time[owner] = pulse.arrival(slot[owner], points[:, 2])
            timed = (TimedSink(grid, tallies, placement, run, setup.beam, pulse), time)

        starts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = []
        vacancies: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for owner, points, outside in found:
            if not len(owner):
                continue
            if outside:
                assert surrounding is not None
                assert surrounding_coefficients is not None
                composition = surrounding.composition
                medium = surrounding_coefficients.take(owner)
                compton = rng.random(len(owner)) < medium.compton_chance
                photo_cdf = medium.photoelectric_cdf
            else:
                composition = setup.composition
                here = crystal.take(owner)
                elastic = rng.random(len(owner)) < here.elastic_chance
                hit = owner[elastic]
                flat = grid.flat(points[elastic], placement.take(hit), run[hit])
                xp.add.at(tallies.voxel_elastic, flat, 1)
                xp.add.at(tallies.elastic, run[hit], 1)
                owner, points = owner[~elastic], points[~elastic]
                here = here.take(xp.flatnonzero(~elastic))
                compton = rng.random(len(owner)) < here.compton_chance
                photo_cdf = here.photoelectric_cdf

            pe = xp.flatnonzero(~compton)
            absorbed = _photoabsorb(
                rng, setup, composition, photo_cdf[pe], energy[owner[pe]],
                owner[pe], points[pe],
            )  # fmt: skip
            cs_owner, cs_points = owner[compton], points[compton]
            cs_energy, cs_direction = compton_electrons(rng, energy[cs_owner])
            if not outside:
                _tally_crystal(
                    rng, setup, grid, tallies, z_of, yield_of, placement, run, x, y,
                    absorbed, cs_owner, cs_points, cs_energy,
                    here.take(xp.flatnonzero(compton)), timed,
                )  # fmt: skip
                if setup.gos:
                    # An outer shell's vacancy has nothing to relax.
                    held = absorbed.shell != OUTER_SHELL
                    vacancies.append(
                        (
                            absorbed.points[held],
                            absorbed.owner[held],
                            absorbed.element[held],
                            absorbed.shell[held],
                        )
                    )
            starts.append(
                (
                    xp.concatenate([absorbed.owner, cs_owner]),
                    xp.concatenate([absorbed.points, cs_points]),
                    xp.concatenate([absorbed.direction, cs_direction]),
                    xp.concatenate([absorbed.energy, cs_energy]),
                    outside,
                )
            )

        if not starts:
            continue
        owner = xp.concatenate([s[0] for s in starts])
        electron_place = placement.take(owner)
        electron_run = run[owner]
        xp.add.at(tallies.electrons, electron_run, 1)
        if gos is not None:
            gos.add(starts, vacancies, run, placement, box, time)
            if gos.electrons >= _TRACKED:
                gos.follow(rng, setup, grid, tallies, box_meshes)
            continue
        passes = track(
            rng,
            media,
            xp.concatenate([s[1] for s in starts]),
            xp.concatenate([s[2] for s in starts]),
            xp.concatenate([s[3] for s in starts]),
            xp.concatenate([xp.full(len(s[0]), s[4]) for s in starts]),
            electron_place,
            box[owner],
            _Owned(grid, tallies, electron_place, electron_run),
        )
        tallies.passes = max(tallies.passes, passes)

    if gos is not None:
        gos.follow(rng, setup, grid, tallies, box_meshes)
    if pulse is not None:
        volume = _sample_volume(setup.mesh) * 1e-12
        return xfel_runs(setup, tallies.to_numpy(), grid, volume, pulse.depth)
    return _process(setup, tallies.to_numpy(), grid)


def _tally_crystal(
    rng: np.random.Generator,
    setup: SimpleSetup,
    grid: _Grid,
    tallies: _Tallies,
    z_of: np.ndarray,
    yield_of: np.ndarray,
    placement: Placement,
    run: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    absorbed: _Absorbed,
    cs_owner: np.ndarray,
    cs_points: np.ndarray,
    cs_energy: np.ndarray,
    cs_coefficients: PhotonCoefficients,
    timed: tuple[TimedSink, np.ndarray] | None = None,
) -> None:
    """What an absorption in the crystal adds besides its electron.

    RADDOSE-3D-style energy, an ionisation of the element (and of the
    exposed region, if the photon was within the aperture), and the
    relaxation of the atom a photoelectron left. ``timed``: in the XFEL
    subprogram, the sink that counts an ionisation only before its voxel's
    cutoff, and each photon's time.
    """
    xp = namespace(absorbed.energy)
    pe = absorbed.owner
    xp.add.at(tallies.raddose, run[pe], absorbed.energy + absorbed.binding)
    if timed is None:
        _ionise(tallies, run[pe], absorbed.element, setup.beam.exposes(x[pe], y[pe]))
    else:
        sink, time = timed
        sink.ionise(
            absorbed.points,
            pe,
            absorbed.element,
            xp.ones(len(pe), dtype=xp.int64),
            time[pe],
        )
    if setup.gos:
        # GOS mode relaxes the atom in full, with the electrons.
        _compton_ions(
            rng, setup, tallies, run, x, y, cs_owner, cs_points, cs_energy,
            cs_coefficients, timed,
        )  # fmt: skip
        return
    shell = absorbed.shell
    shell_yield = xp.where(
        shell >= 0, yield_of[absorbed.element, xp.maximum(shell, 0)], 0.0
    )
    left, resolved = _relaxation(
        z_of[absorbed.element], shell, absorbed.binding, shell_yield, rng
    )
    flat = grid.flat(absorbed.points, placement.take(pe), run[pe])
    xp.add.at(tallies.dose, flat, left)
    xp.add.at(tallies.resolved, flat, resolved)

    _compton_ions(
        rng, setup, tallies, run, x, y, cs_owner, cs_points, cs_energy,
        cs_coefficients,
    )  # fmt: skip


def _compton_ions(
    rng: np.random.Generator,
    setup: SimpleSetup,
    tallies: _Tallies,
    run: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    cs_owner: np.ndarray,
    cs_points: np.ndarray,
    cs_energy: np.ndarray,
    cs_coefficients: PhotonCoefficients,
    timed: tuple[TimedSink, np.ndarray] | None = None,
) -> None:
    """A Compton scattering's RADDOSE-3D-style energy and ionisation."""
    xp = namespace(cs_energy)
    xp.add.at(tallies.raddose_compton, run[cs_owner], cs_energy)
    cs_element = choose(cs_coefficients.compton_cdf, rng.random(len(cs_owner)))
    if timed is None:
        exposed = setup.beam.exposes(x[cs_owner], y[cs_owner])
        _ionise(tallies, run[cs_owner], cs_element, exposed)
    else:
        sink, time = timed
        sink.ionise(
            cs_points,
            cs_owner,
            cs_element,
            xp.ones(len(cs_owner), dtype=xp.int64),
            time[cs_owner],
        )


def _ionise(
    tallies: _Tallies, run: np.ndarray, element: np.ndarray, exposed: np.ndarray
) -> None:
    """``addIonisation``."""
    xp = namespace(run)
    xp.add.at(tallies.ionisations, run, 1)
    xp.add.at(tallies.element_ions, (run, element), 1)
    xp.add.at(tallies.element_ions_exposed, (run[exposed], element[exposed]), 1)


def _in_boxes(
    meshes: list[Mesh],
    box: np.ndarray,
    points: np.ndarray,
    photons: np.ndarray,
    placement: Placement,
) -> np.ndarray:
    """``calculateCrystalOccupancySurrounding`` for each photon's surrounding."""
    xp = namespace(points)
    result = xp.zeros(len(photons), dtype=bool)
    for index, mesh in enumerate(meshes):
        group = xp.flatnonzero(box[photons] == index)
        if not len(group):
            continue
        result[group] = inside(mesh, points[group], placement.take(photons[group]))
    return result


def _through_surrounding(
    rng: np.random.Generator,
    setup: SimpleSetup,
    crystal: PhotonCoefficients,
    medium: PhotonCoefficients,
    x: np.ndarray,
    y: np.ndarray,
    front: np.ndarray,
    box: np.ndarray,
    meshes: list[Mesh],
    placement: Placement,
    reach: float,
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """The photons' paths with a surrounding: where each interacts, if it does.

    From the surrounding's front face, with its photoelectric and Compton
    coefficients, up to the crystal's front face; from there, with all the
    crystal's; and having crossed the crystal, from its back face, with the
    surrounding's again. A photon beside the crystal crosses the surrounding
    alone. As RADDOSE-3D has it since #49: the crystal's distance was
    measured from the surrounding's face, and a photon that crossed the
    crystal had its chance behind it only if that distance ended in the
    surrounding.
    """
    xp = namespace(x)
    n = len(x)
    outer = xp.zeros(n)
    for index, mesh in enumerate(meshes):
        chosen = xp.flatnonzero(box == index)
        if len(chosen):
            outer[chosen] = entry_depth(
                mesh, x[chosen], y[chosen], placement.take(chosen)
            )
    tracked = ~xp.isnan(outer)
    through_surrounding = front != outer
    hitting = ~xp.isnan(front)
    found: list[tuple[np.ndarray, np.ndarray, bool]] = []

    # In front of the crystal, or beside it.
    first = -medium.photon_mean_free_path_nm * xp.log(rng.random(n))
    first = xp.where(tracked & through_surrounding, first, 0.0)
    in_front = tracked & through_surrounding & hitting & (first < xp.abs(front - outer))
    owner = xp.flatnonzero(in_front)
    found.append(
        (
            owner,
            xp.stack([x[owner], y[owner], outer[owner] + first[owner]], axis=1),
            True,
        )
    )
    beside = xp.flatnonzero(tracked & ~hitting)
    points = xp.stack([x[beside], y[beside], outer[beside] + first[beside]], axis=1)
    in_box = _in_boxes(meshes, box, points, beside, placement)
    found.append((beside[in_box], points[in_box], True))

    # In the crystal, from its front face.
    crossing = xp.flatnonzero(hitting & ~in_front)
    travel = -crystal.total_mean_free_path_nm[crossing] * xp.log(
        rng.random(len(crossing))
    )
    points = xp.stack([x[crossing], y[crossing], front[crossing] + travel], axis=1)
    in_crystal = xp.zeros(len(crossing), dtype=bool)
    near = xp.flatnonzero(travel <= reach * 1000)
    in_crystal[near] = inside(setup.mesh, points[near], placement.take(crossing[near]))
    found.append((crossing[in_crystal], points[in_crystal], False))

    # Behind it: every photon that crossed it.
    behind = crossing[~in_crystal]
    if len(behind):
        back = entry_depth(
            setup.mesh, x[behind], y[behind], placement.take(behind), crossing=1
        )
        again = -medium.photon_mean_free_path_nm[behind] * xp.log(
            rng.random(len(behind))
        )
        points = xp.stack([x[behind], y[behind], back + again], axis=1)
        in_box = _in_boxes(meshes, box, points, behind, placement)
        found.append((behind[in_box], points[in_box], True))
    return found


def _sample_volume(mesh: Mesh) -> float:
    """``getSampleVolume``: the mesh's volume from its triangles' planes, um^3.

    Each triangle's area, by Heron's formula, times its plane's distance from
    the origin, over three: exact for a convex crystal around the origin.
    """
    _, offsets = triangle_planes(mesh)
    corners = np.asarray(mesh.corners())
    a = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
    b = np.linalg.norm(corners[:, 2] - corners[:, 1], axis=1)
    c = np.linalg.norm(corners[:, 0] - corners[:, 2], axis=1)
    p = (a + b + c) / 2
    area = np.power(p * (p - a) * (p - b) * (p - c), 0.5)
    return float(np.sum(np.abs((np.asarray(offsets) * area) / 3)))


def _pulse(exposure: float, window: float | None = None) -> tuple[float, float]:
    """``PULSE_LENGTH`` and ``PULSE_BIN_LENGTH``: ``setUpPulse``.

    A top-hat pulse lasts the exposure, as given, as since RADDOSE-3D #58: it
    was rounded to whole femtoseconds, so a pulse under 0.5 fs had none. A
    Gaussian pulse's FWHM is the exposure, and it lasts its window. The bins
    are a top-hat's as long as the exposure.
    """
    exposure = float(exposure)
    length = exposure if window is None else window * exposure
    if exposure <= 1:
        return length, 0.01
    if exposure <= 50:
        return length, 0.1
    return length, 1.0


#: Each voxel is measured at the midpoints of this many slices along each
#: axis, for the exposed volume: midpoints never fall on an aperture's edge
#: aligned with the voxels, which the voxels' centres do.
EXPOSED_SLICES = 4


def _exposed_region(setup: SimpleSetup, grid: _Grid) -> tuple[np.ndarray, float]:
    """``exposedRegion``: the voxels in the beam, and the volume's scale.

    A voxel is in the exposed region if its centre is within the aperture
    with the crystal where the wedge puts it -- offset, translated and
    turned, as ``setUpRotatedVertices`` puts it: at the wedge's start for a
    still or a pulse, or at any of a rotation's angles, a step of its
    angular resolution apart. Until RADDOSE-3D #66 the voxel's own position
    in the crystal was tested, as though the crystal stood centred and
    unturned, so an offset or a rotation moved the beam but not the region
    (issue #17).

    Returns
    -------
    numpy.ndarray
        ``(nx, ny, nz)``: whether each voxel is in the exposed region.
    float
        The share of the crystal's extent in the aperture so placed, over
        its share centred and unturned, each measured at the midpoints of
        :data:`EXPOSED_SLICES` slices of every voxel. The exposed volume,
        the aperture's area by the crystal's depth, is scaled by it, so a
        beam hanging off an offset crystal's edge, or crossing a turned
        crystal's slant, is allowed for. Exactly one for a crystal centred
        and unturned.
    """
    ppm = setup.pixels_per_micron
    vertices = np.asarray(setup.mesh.vertices, dtype=float)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    centres, midpoints = [], []
    for axis, n in enumerate(grid.size):
        index = np.arange(n)
        centres.append((index / ppm) + grid.minimum[axis])
        fractions = ((np.arange(EXPOSED_SLICES) + 0.5) / EXPOSED_SLICES) - 0.5
        along = (low[axis] + ((index[:, None] + fractions[None, :]) / ppm)).ravel()
        midpoints.append(along[(along >= low[axis]) & (along <= high[axis])])

    start, end = setup.start_angle, setup.end_angle
    if setup.xfel or abs(start - end) < setup.angular_resolution:
        angles = [start]
    else:
        steps = math.ceil(abs(end - start) / setup.angular_resolution)
        angles = [start + ((j / steps) * (end - start)) for j in range(steps + 1)]

    def placed(axes: list[np.ndarray]) -> np.ndarray:
        """Within the aperture at any of the angles."""
        x, y, z = np.meshgrid(*axes, indexing="ij")
        inside = np.zeros(x.shape, dtype=bool)
        for angle in angles:
            # As each photon's: "convert to 0-2pi", then translate, then turn.
            angle = angle - (math.trunc(angle / (2 * math.pi)) * 2 * math.pi)
            offset = [
                setup.start_offset[axis]
                + (setup.translation_per_radian[axis] * (angle - start))
                for axis in range(3)
            ]
            cos, sin = math.cos(angle), math.sin(angle)
            lab_x = ((x + offset[0]) * cos) + ((z + offset[2]) * sin)
            lab_y = y + offset[1]
            inside |= setup.beam.exposes(lab_x * 1000, lab_y * 1000)
        return inside

    x, y = np.meshgrid(midpoints[0], midpoints[1], indexing="ij")
    centred = int(setup.beam.exposes(x * 1000, y * 1000).sum()) * len(midpoints[2])
    share = int(placed(midpoints).sum())
    return placed(centres), (share / centred) if centred else 1.0


def _exposed_volume(
    setup: SimpleSetup, depth_nm: float, volume_cm3: float, scale: float
) -> float:
    """The exposed region's volume, cm^3.

    The aperture's area by the crystal's depth, no more than the crystal, as
    for a crystal centred and unturned; then scaled as :func:`_exposed_region`
    says, and still no more than the crystal.
    """
    centred = min(setup.beam.exposed_area_nm2() * depth_nm * 1e-21, volume_cm3)
    return min(centred * scale, volume_cm3)


def _process(setup: SimpleSetup, tallies: _Tallies, grid: _Grid) -> list[SimpleRun]:
    """``processDose``: each run's rows of ``outputMC.CSV`` and ``outputXFEL.CSV``."""
    nx, ny, nz = grid.size
    pulse_energy = (setup.flux * setup.exposure) * (setup.photon_energy * KEV_TO_JOULES)
    real_photons = pulse_energy / (setup.photon_energy * KEV_TO_JOULES)
    scale = real_photons / setup.photons

    vertices = np.asarray(setup.mesh.vertices)
    z_dimension = 1000 * float(vertices[:, 2].max() - vertices[:, 2].min())
    voxel_length = math.pow(setup.pixels_per_micron, -1) * 1000
    length_ratio = z_dimension / voxel_length
    voxel_mass = (setup.density * math.pow(setup.pixels_per_micron, -3) * 1e-12) / 1000
    volume = _sample_volume(setup.mesh) * 1e-12
    mass = (setup.density * volume) / 1000
    counts = np.asarray(setup.composition.counts, dtype=float)
    cell_volume = float(setup.composition.cell_volume)
    atoms_of = counts * (volume * 1e24) / cell_volume
    total_atoms = float(np.sum(counts)) * (volume * 1e24) / cell_volume
    exposed_voxels, exposed_scale = _exposed_region(setup, grid)
    exposed_volume = _exposed_volume(setup, z_dimension, volume, exposed_scale)
    exposed_mass = (setup.density * exposed_volume) / 1000
    fraction = exposed_volume / volume
    z_of = [e.atomic_number for e in setup.composition.elements]

    # The voxels the XFEL time cut keeps: all, unless the pulse is very short.
    length, bin_ = _pulse(setup.exposure)
    last = np.array(
        [
            ((1 / _SPEED_OF_LIGHT) * ((z_dimension / 1e9) / nz) * (c + 1) * 1e15)
            + length
            for c in range(nz)
        ]
    )
    kept = (0 * bin_) < last - (1 * bin_)
    dose = tallies.dose.reshape(setup.runs, nx, ny, nz)
    resolved_all = tallies.resolved.reshape(setup.runs, nx, ny, nz)
    elastic_all = tallies.voxel_elastic.reshape(setup.runs, nx, ny, nz)
    results = []
    for r in range(setup.runs):
        to_joules = scale * KEV_TO_JOULES
        joules = dose[r] * to_joules
        rd3d = ((tallies.raddose[r] * to_joules) / mass) / 1e6 + (
            (tallies.raddose_compton[r] * to_joules) / mass
        ) / 1e6
        # In simple mode, outputXFEL.CSV's doses are the Monte Carlo's own, as
        # since RADDOSE-3D #56: the GOS tally there held only the binding
        # energies of atoms that do not relax and the slowest electrons.
        resolved = (resolved_all[r] if setup.gos else dose[r]) * to_joules
        cut = resolved * kept[None, None, :]
        voxel_elastic = elastic_all[r] * scale
        total_elastic = float(tallies.elastic[r] * scale)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = voxel_elastic / total_elastic
            dwd = float(np.sum(np.where(voxel_elastic > 0, cut * share, 0.0)))
            column_energy = cut.sum(axis=2)
            column_elastic = voxel_elastic.sum(axis=2)
            coarse = float(
                np.sum(
                    np.where(
                        (column_elastic > 0) & (column_energy > 0),
                        column_energy * (column_elastic / total_elastic),
                        0.0,
                    )
                )
            )
        xfel_ader = (float(cut[exposed_voxels].sum()) / exposed_mass) / 1e6

        ions = math.floor(tallies.ionisations[r] * scale + 0.5)
        per_element: dict[int, float] = {}
        non_h_ions = non_h_atoms = 0.0
        for e, z in enumerate(z_of):
            if tallies.element_ions[r, e] == 0:
                continue
            exposed = math.floor(tallies.element_ions_exposed[r, e] * scale + 0.5)
            per_element[z] = exposed / (atoms_of[e] * fraction)
            if z != 1:
                non_h_ions += exposed
                non_h_atoms += atoms_of[e] * fraction
        with np.errstate(invalid="ignore", divide="ignore"):
            diffraction = np.float64(total_elastic) / np.float64(xfel_ader)
            per_non_h = np.float64(non_h_ions) / np.float64(non_h_atoms)
        results.append(
            SimpleRun(
                rd3d_adwc=rd3d,
                rd3d_ader=(rd3d * mass) / exposed_mass,
                mc_adwc=(float(joules.sum()) / mass) / 1e6,
                mc_ader=(float(joules[exposed_voxels].sum()) / exposed_mass) / 1e6,
                elastic=total_elastic,
                xfel_adwc=(float(cut.sum()) / mass) / 1e6,
                xfel_ader=xfel_ader,
                diffraction_efficiency=float(diffraction),
                ions_per_atom=(ions / total_atoms) / fraction,
                ions_per_non_h_atom=float(per_non_h),
                resolved_no_cut=(float(resolved.sum()) / mass) / 1e6,
                resolved_no_cut_exposed=(
                    float(resolved[exposed_voxels].sum()) / exposed_mass
                )
                / 1e6,
                gos=setup.gos,
                dwd_coarse=(coarse / (voxel_mass * length_ratio)) / 1e6,
                dwd=(dwd / voxel_mass) / 1e6,
                ions_per_element=per_element,
                diagnostics={
                    "electrons": float(tallies.electrons[r]),
                    "passes": float(tallies.passes),
                },
            )
        )
    return results
