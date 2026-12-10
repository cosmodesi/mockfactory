"""
The catalog pipeline, from an alternative merged target list run to clustering catalogs.

One call per tracer takes the potential assignments and the fiber assignments of a mock and
returns everything a measurement reads. The stages are the survey pipeline's and each is
available on its own; what this adds is that nothing is written between them.

The random catalogs dominate the cost and are independent of one another, so they are built in
parallel. Building is all of the cost; what is left, giving a catalog the number density and
the weight that follows from it, needs a quantity measured on the data and on the first random
catalog, so it waits until every catalog is built and then takes seconds. Measuring it on the
first random catalog is what the survey pipeline does too.
"""

import logging
import os
from pathlib import Path

import numpy as np

from .clustering import (get_redshift_range, make_clustering_data, make_clustering_randoms,
                         compute_nn_completeness)
from .combine import combine_data, count_tiles, read_random_imaging
from .full import get_max_priority, make_full_data, make_full_randoms
from .nz import (add_nz_weights, compute_completeness_per_ntile, compute_nz, get_fkp_p0,
                 write_nz)
from .utils import as_table, get_galactic_cap, fork_map
from .veto import (add_frac_tlobs, apply_veto_data, apply_veto_randoms, get_frac_tlobs,
                   get_mask_bits, get_custom_masks)


logger = logging.getLogger('lsscat.pipeline')


#: Fraction of a mock kept so that its density matches the one the real survey found, per
#: tracer and survey. The survey pipeline draws this without a seed.
SUBSAMPLE = {('LRG', 'DA2'): (0.99, None), ('ELG', 'DA2'): ([0.91, 0.7], 1.5),
             ('QSO', 'DA2'): ([0.97, 1.], 2.1), ('LRG', 'Y1'): (0.976, None),
             ('ELG', 'Y1'): ([0.69, 0.54], 1.5), ('QSO', 'Y1'): (0.66, None)}


#: Everything a random catalog needs that does not depend on which one it is. It is put here,
#: rather than passed, so that a forked worker inherits it instead of having it pickled: the
#: good locations alone are a couple of hundred megabytes and the data catalog is read by every
#: worker.
_context = {}


def _write_h5_value(group, key, value):
    """
    Write ``value`` as ``key`` of the :mod:`h5py` group ``group``, with its type in the ``kind`` attribute, for
    :func:`_read_h5_value`: None, bool, int, float, str, Path, array, Table, and dict (string keys), tuple and list of those.
    """
    from astropy.table import Table
    from ..tables import write_h5_table
    if value is None:
        group.create_group(key).attrs['kind'] = 'none'
    elif isinstance(value, Table):
        subgroup = group.create_group(key)
        write_h5_table(subgroup, value)
        subgroup.attrs['kind'] = 'table'
    elif isinstance(value, dict):
        subgroup = group.create_group(key)
        subgroup.attrs['kind'], subgroup.attrs['keys'] = 'dict', list(value)
        for name, item in value.items(): _write_h5_value(subgroup, name, item)
    elif isinstance(value, (tuple, list)):
        subgroup = group.create_group(key)
        subgroup.attrs['kind'], subgroup.attrs['length'] = type(value).__name__, len(value)
        for index, item in enumerate(value): _write_h5_value(subgroup, str(index), item)
    elif isinstance(value, (bool, int, float, str, Path)):
        kind = 'path' if isinstance(value, Path) else type(value).__name__
        group.create_dataset(key, data=str(value) if kind == 'path' else value).attrs['kind'] = kind
    else:
        value = np.asarray(value)
        if value.dtype.kind == 'U':
            from ..tables import encode_unicode
            dataset = group.create_dataset(key, data=encode_unicode(value))
            dataset.attrs['unicode'] = True
        else:
            dataset = group.create_dataset(key, data=value)
        dataset.attrs['kind'] = 'array'


def _read_h5_value(item):
    """Return the value :func:`_write_h5_value` wrote to the :mod:`h5py` group or dataset ``item``."""
    from ..tables import read_h5_table, decode_unicode
    kind = item.attrs['kind']

    def as_str(value):
        return value.decode() if isinstance(value, bytes) else str(value)

    if kind == 'none': return None
    if kind == 'table': return read_h5_table(item)
    if kind == 'dict': return {as_str(name): _read_h5_value(item[as_str(name)]) for name in item.attrs['keys']}
    if kind in ('tuple', 'list'):
        values = [_read_h5_value(item[str(index)]) for index in range(int(item.attrs['length']))]
        return tuple(values) if kind == 'tuple' else values
    if kind == 'array':
        value = item[...]
        return decode_unicode(value) if item.attrs.get('unicode', False) else value
    value = item[()]
    if kind == 'str': return as_str(value)
    if kind == 'path': return Path(as_str(value))
    return {'bool': bool, 'int': int, 'float': float}[kind](value)


def write_context(fn, context):
    """Write the context dict of the deferred randoms (:func:`run_tracer` ``defer_randoms``) to the HDF5 file ``fn``, atomically."""
    import h5py
    fn = Path(fn)
    fn.parent.mkdir(parents=True, exist_ok=True)
    tmp_fn = '{}.{:d}.tmp'.format(fn, os.getpid())
    with h5py.File(tmp_fn, 'w') as file:
        for key, value in context.items(): _write_h5_value(file, key, value)
        file.attrs['keys'] = list(context)
    os.replace(tmp_fn, fn)


def read_context(fn):
    """Return the context dict :func:`write_context` wrote to ``fn``."""
    import h5py
    with h5py.File(fn, 'r') as file:
        return {key.decode() if isinstance(key, bytes) else str(key): _read_h5_value(file[key]) for key in file.attrs['keys']}


def read_hpmaps(hpmap_dir, tracer, nside=256):
    """
    Return the northern and southern observing condition maps used for the map veto of ``tracer``.

    Parameters
    ----------
    hpmap_dir : str, Path
        Directory of the LSS ``{name}_mapprops_healpix_nested_nside{nside}_{N,S}.fits`` maps.
    tracer : str
        Tracer; ELG reads the ELG_LOPnotqso maps, BGS the BGS_BRIGHT ones.
    nside : int, default=256
        HEALPix resolution of the maps.

    Returns
    -------
    maps_north, maps_south : array
    """
    import fitsio
    name = 'ELG_LOPnotqso' if 'ELG' in tracer else ('BGS_BRIGHT' if 'BGS' in tracer else tracer)
    return tuple(fitsio.read(Path(hpmap_dir) / '{}_mapprops_healpix_nested_nside{:d}_{}.fits'.format(name, nside, region))
        for region in ('N', 'S'))


def _get_random(randoms, i):
    """Return random catalog ``i``, reading it if what was given is a path or a callable."""
    array = randoms[i]
    if isinstance(array, str):
        import fitsio
        array = fitsio.read(array)
    elif callable(array):
        array = array(i)
    return as_table(array)


def _make_clustering_randoms(i):
    """
    Build one clustering random catalog, from the context the parent set up.

    Returns the whole catalog and its two galactic caps, or, when the parent asked for them to
    be written, only what the caller needs to know about them.
    """
    import time
    context = _context
    # seconds spent in each step, logged at the end, to see where the time of a random goes
    timings, start = {}, time.time()

    def lap(step):
        nonlocal start
        now = time.time()
        timings[step] = now - start
        start = now

    array = _get_random(context['randoms'], i)
    lap('read')
    if not context['full_randoms']:
        imaging = read_random_imaging(i, tracer=context['tracer']) \
            if context['random_imaging'] is None else context['random_imaging'][i]
        tiles = None if context['random_tiles'] is None else context['random_tiles'][i]
        array = make_full_randoms(array, context['tracer'], notqso=context['notqso'],
                                  good_tilelocid=context['good_tilelocid'], imaging=imaging,
                                  tiles=tiles)
        lap('full')
        array = apply_veto_randoms(array, context['maxp'], bits=context['bits'],
                                   maps_north=context['maps_north'],
                                   maps_south=context['maps_south'],
                                   custom_masks=context['custom_masks'])
        lap('veto')
    if context['mask_random_targetid'] is not None:
        keep = ~np.isin(np.asarray(array['TARGETID']), context['mask_random_targetid'][i])
        logger.info('random {:d}: location mask removes {:d} of {:d}'.format(i, int((~keep).sum()), len(keep)))
        array = array[keep]
        lap('mask')
    array = add_frac_tlobs(array, context['frac_tlobs'], missing=context['missing_frac_tlobs'],
                           data=context['full'])
    lap('frac_tlobs')
    array = make_clustering_randoms(array, context['clustering'], seed=i,
                                    tracer=context['tracer'],
                                    completeness=context['completeness'])
    lap('clustering')
    logger.info('random {:d}: {:d} clustering randoms'.format(i, len(array)))

    def log_timings():
        logger.info('random {:d} timings: {} (total {:.0f} s)'.format(
            i, ', '.join('{} {:.1f} s'.format(step, seconds) for step, seconds in timings.items()), sum(timings.values())))

    if _context.get('caps', None) is None:
        log_timings()
        return i, array, None
    array, split, writes = _finish_random(i, array)
    lap('weights')
    if writes:
        write_catalogs(writes, numproc=1)
        lap('write')
        log_timings()
        # Written here, so the catalog never has to travel back to the parent.
        return i, None, None
    log_timings()
    return i, array, split


def _finish_random(i, array):
    """
    Give one clustering random catalog its density and weight and split it by galactic cap.

    The files it should become are returned rather than written, so that the writing of every
    catalog can be done at once. Writing a fits file is not limited by the disk but by turning
    the array into what a fits file holds, which is byte order conversion under the global
    interpreter lock: threads do not help and processes do.
    """
    context = _context
    split = {}
    ngc = get_galactic_cap(array['RA'], array['DEC'])
    for cap, select in [('NGC', ngc), ('SGC', ~ngc)]:
        nz, weight_ntile, completeness_ntile = context['caps'][cap]
        split[cap] = add_nz_weights(array[select], nz, context['zmin'], context['dz'],
                                    context['p0'], weight_ntile, completeness_ntile,
                                    randoms=True, completeness=context['completeness'])
    writes = []
    if context['output_dir'] is not None:
        name = context['name']
        # the whole random, both caps in one file, is what the two cap files hold together: optional (write_all_randoms)
        if context.get('write_all_randoms', True):
            writes.append((Path(context['output_dir']) / '{}_{:d}_clustering.ran.h5'.format(name, i), array))
        writes += [(Path(context['output_dir']) / '{}_{}_{:d}_clustering.ran.h5'.format(name, cap, i),
                    split[cap]) for cap in split]
    return array, split, writes


def make_vetoed_full_data(data, assignments, tracer, notqso=False, targets=None, good_tilelocid=None,
                          hpmaps=None, bits=None, custom_masks=None, mask_targetid=None, fracz_mode='ran'):
    """
    Return the full data catalog with every veto applied, what the survey pipeline writes as ``{tracer}_full_HPmapcut.dat``. It
    depends on nothing drawn at random, so it is the same catalog the clustering catalogs of a mock were cut from.

    Parameters
    ----------
    data : array, callable
        Combined potential assignments (see :func:`~mockfactory.desi.lsscat.full.make_full_data`), or a function returning them,
        called here so that they can be dropped once the full catalog is built, or an object with ``narrow()`` and ``wide(rows)``
        (:func:`~mockfactory.desi.lsscat.combine.potential_data`).
    assignments, tracer, notqso, targets, good_tilelocid, hpmaps, bits, custom_masks, mask_targetid, fracz_mode
        See :func:`run_tracer`.

    Returns
    -------
    full : Table
        The vetoed full data catalog.
    """
    maxp = get_max_priority(tracer, notqso=notqso)
    if bits is None:
        bits = get_mask_bits(tracer)
    if custom_masks is None:
        custom_masks = get_custom_masks(tracer)
    maps_north, maps_south = hpmaps if hpmaps is not None else (None, None)
    logger.info('--- {}: full data ---'.format(tracer))
    # an object with narrow() and wide(rows) is read in two passes by make_full_data
    if callable(data) and not hasattr(data, 'narrow'):
        data = data()
    full = make_full_data(data, assignments, tracer, targets=targets, notqso=notqso,
                          good_tilelocid=good_tilelocid, fracz_mode=fracz_mode)
    # The combined potential assignments have done their work, and they are the largest thing
    # here: seven gigabytes against the four the full catalog keeps. Dropped before the random
    # workers fork, so that they do not inherit it either.
    del data
    logger.info('--- {}: vetoes ---'.format(tracer))
    full = apply_veto_data(full, maxp, bits=bits, maps_north=maps_north, maps_south=maps_south,
                           custom_masks=custom_masks, mask_targetid=mask_targetid)
    return full


def write_full_data(full, output_dir, tracer, notqso=False, completeness='fracz'):
    """
    Write the vetoed full data catalog as ``{tracer}[notqso]_full_HPmapcut.dat.h5``, named after the targeting class as the
    survey names it, not after the clustering sample cut from it. With the nearest neighbour completeness, its weight goes in
    ``NEW_WEIGHTFRACZ``, the survey's name for it.

    Parameters
    ----------
    full : array
        Vetoed full data catalog (:func:`make_vetoed_full_data`).
    output_dir : str, Path
        Directory to write in.
    tracer : str
        Targeting class.
    notqso : bool, default=False
        Whether the quasar targets were rejected (named ``{tracer}notqso``).
    completeness : str, default='fracz'
        'fracz' or 'nn' (adds ``NEW_WEIGHTFRACZ``).

    Returns
    -------
    fn : Path
        The file written.
    """
    full = as_table(full)
    if completeness == 'nn':
        full = full.copy(copy_data=False)
        full['NEW_WEIGHTFRACZ'] = compute_nn_completeness(full)
    fn = Path(output_dir) / '{}{}_full_HPmapcut.dat.h5'.format(tracer, 'notqso' if notqso else '')
    write_catalog(full, fn)
    return fn


def run_deferred_randoms(contexts, read_rows, indices=None, numproc=1):
    """
    Make the random catalogs :func:`run_tracer` deferred (``defer_randoms``) for several mocks: for each random index, its rows read
    once (``read_rows(i)``, e.g. :func:`~mockfactory.desi.lsscat.combine.read_dupran_rows`), then each mock's catalog made from them
    and written, ``numproc`` mocks at a time in forked processes that share the rows and the contexts. The same catalogs as run_tracer
    makes, the survey's random catalogs read once for all the mocks instead of once each.

    Parameters
    ----------
    contexts : list
        The files run_tracer saved (``defer_randoms``), one per mock, all of the same tracer.
    read_rows : callable
        Returns the rows of random catalog ``i``.
    indices : list, default=None
        The random catalogs to make; all but the first (which run_tracer made) by default.
    numproc : int, default=1
        Mocks made at a time.
    """
    from .combine import select_dupran_randoms
    loaded = [read_context(context_fn) for context_fn in contexts]
    if indices is None: indices = range(1, loaded[0]['nrandoms'])
    for i in indices:
        logger.info('--- random {:d} of {:d} mocks ---'.format(i, len(loaded)))
        rows = read_rows(i)

        def make(context):
            """Make and write random ``i`` of the mock of ``context``, from the rows shared by all the mocks."""
            context = dict(context)
            bad_tilelocid = context.pop('bad_tilelocid')
            context.pop('nrandoms')
            _context.clear()
            _context.update(context, randoms={i: select_dupran_randoms(rows, bad_tilelocid)})
            _make_clustering_randoms(i)
            _context.clear()

        fork_map(make, loaded, numproc=numproc)
        del rows


def run_tracer(data, randoms, assignments, tracer, notqso=False, targets=None,
               random_imaging=None, random_tiles=None, good_tilelocid=None, hpmaps=None, survey='DA2',
               completeness='fracz', nbits=128, missing_frac_tlobs=1., seed=0, zrange=None,
               subsample=None, zsplit=None, data_selection=None, columns=(), name=None, output_dir=None,
               numproc=1,
               numproc_randoms=None,
               keep=True, bits=None, custom_masks=None, write_full=False, full_randoms=False,
               mask_targetid=None, mask_random_targetid=None, write_all_randoms=True, defer_randoms=None, fracz_mode='ran'):
    """
    Run every stage for one tracer, and return its clustering catalogs.

    Parameters
    ----------
    data : array, callable
        Combined potential assignments, from :func:`~mockfactory.desi.lsscat.combine.combine_data`.
    randoms : list
        The random catalogs, each carrying the mock's ``PRIORITY``. An entry may be an array,
        the path of a file to read, or a function of the index returning one; the last two keep
        the parent from holding every catalog at once, which at eighteen of them is well over a
        hundred gigabytes.
    assignments : array
        Fibers given, from :func:`~mockfactory.desi.lsscat.combine.read_assignments`.
    tracer : str
        Target class.
    notqso : bool, default=False
        Whether to reject targets that are also quasar targets.
    targets : array, default=None
        Target catalog, for the imaging columns.
    random_imaging : list, default=None
        Imaging columns of each parent random catalog, from
        :func:`~mockfactory.desi.lsscat.combine.read_random_imaging`. Read on demand when not
        given.
    random_tiles : list, default=None
        Tile counts of each random catalog, from
        :func:`~mockfactory.desi.lsscat.combine.count_tiles`. Counted on demand when not
        given. They depend on the random catalog and on which locations gave a usable
        spectrum, and on nothing the mock decides, so several mocks sharing a set of randoms
        can count once and hand the result to each.
    good_tilelocid : array, default=None
        Locations the real survey got a usable spectrum from, from
        :func:`~mockfactory.desi.lsscat.combine.read_good_tilelocid`.
    hpmaps : tuple, default=None
        Northern and southern observing condition maps, from :func:`read_hpmaps`. The map veto
        is skipped when not given.
    completeness : str, default='fracz'
        How to weight the targets that were not observed; see
        :func:`~mockfactory.desi.lsscat.clustering.make_clustering_data`.
    missing_frac_tlobs : float, str, default=1.
        What to give a random whose set of tiles the data does not have; see
        :func:`~mockfactory.desi.lsscat.veto.add_frac_tlobs`.
    seed : int, default=0
        Seed of the subsampling draw. Each random catalog is resampled with its own index, so
        the result does not depend on how many run at once or in what order.
    zrange : tuple, default=None
        Redshift range. Defaults to the tracer's own.
    subsample : float, list, default=None
        Density matching fraction. Defaults to the survey's value for the tracer.
    zsplit : float, default=None
        Redshift dividing the two fractions when ``subsample`` is a list of two.
    columns : tuple, default=()
        Extra columns to carry into the clustering catalogs, beyond the ones a measurement
        needs. A mock's own truth, such as ``TRUEZ``, comes through here.
    data_selection : callable, default=None
        Any further cut on the sample, handed the vetoed full catalog and returning a boolean
        array. The bright galaxy variants are an absolute magnitude cut,
        ``data_selection=absmag_selection(get_bgs_absmag_cut())``; see
        :func:`~mockfactory.desi.lsscat.clustering.make_clustering_data`.
    name : str, default=None
        Name the catalogs are written under. Defaults to the tracer, with ``notqso`` appended
        where it applies; a bright galaxy variant is usually named after its cut, as in
        ``BGS_BRIGHT-21.5``.
    output_dir : str, default=None
        Where to write the catalogs. Nothing is written when not given.
    numproc : int, default=1
        Number of random catalogs to process at once. They are independent, and at eighteen
        randoms they are about nineteen twentieths of the work. Each worker holds one random
        catalog and what it builds from it, so this trades memory for time.
    numproc_randoms : int, default=None
        Workers for the random loop alone, where the memory goes. Defaults to ``numproc``.
        Each worker holds one random catalog and everything built from it, so the peak scales
        with this and not with ``numproc``: one at a time is the cheapest the stage gets, and
        it leaves the writes parallel. With four randoms of a bright mock the peak is about
        37 GB at four workers, so five mocks fit a 512 GB node; at one it is a quarter of that.
    keep : bool, default=True
        Whether to return the random catalogs as well as writing them. Setting it to False,
        with ``output_dir``, keeps the parent from accumulating them -- each worker writes its
        own and hands back nothing, which is what makes ``numproc_randoms`` the whole of the
        random stage's memory.

    Returns
    -------
    clustering_data : dict
        The whole catalog under ``'ALL'`` and one entry per galactic cap.
    clustering_randoms : dict
        The same, each holding a list over the random catalogs.

    bits : list, str, default=None
        Imaging mask bits to veto, on the data and on the randoms alike. Defaults to the
        tracer's own, from :func:`~mockfactory.desi.lsscat.veto.get_mask_bits`. A mock whose
        targets were already cut on other bits upstream has to name them here: the randoms
        never saw that cut, and a mask applied to one side only is an angular selection the
        randoms cannot describe.
    custom_masks : list, default=None
        Custom mask files of circles and rectangles, on the data and on the randoms alike. Defaults to
        the tracer's own, from :func:`~mockfactory.desi.lsscat.veto.get_custom_masks`; ``[]`` for none.
    write_full : bool, default=False
        Whether to write the vetoed full data catalog too, with ``output_dir``; see
        :func:`write_full_data`. The angular upweights of a measurement read it.
    full_randoms : bool, default=False
        Whether ``randoms`` are already the vetoed full randoms of the tracer, from
        :func:`~mockfactory.desi.lsscat.combine.read_dupran_randoms`, carrying ``NTILE``,
        ``TILES`` and ``PHOTSYS``. They then skip
        :func:`~mockfactory.desi.lsscat.full.make_full_randoms` and the random veto, and
        ``random_imaging`` and ``random_tiles`` are not used.
    mask_targetid : array, default=None
        Targets to remove, for an object level mask of fiber locations: removed from the full
        data with the vetoes, before anything is measured on it (``COMP_TILE``,
        ``FRAC_TLOBS_TILES``, n(z), completeness per number of tiles), as the survey pipeline
        does from LSS v2.2 on. From the mock's raw potential assignments, as
        :func:`~mockfactory.desi.lsscat.combine.mask_bad_petal_night_targetid` gives them for the
        bad petal nights; ``data`` cannot give them, having lost the locations outside
        ``good_tilelocid``.
    fracz_mode : str, default='ran'
        How ``FRACZ_TILELOCID`` shares the unassigned targets among fiber locations: ``'ran'`` or ``'smooth'``, see
        :func:`~mockfactory.desi.lsscat.full.make_full_data`.
    mask_random_targetid : list, default=None
        The same mask on the randoms, one array of random ``TARGETID`` per random catalog, from
        the survey's raw ``rancomb_{i}{program}wdupspec_zdone`` rows of the same index (the
        dupran randoms have lost the rejected locations too), as
        :func:`~mockfactory.desi.lsscat.combine.read_bad_petal_night_random_targetid` gives them
        for the bad petal nights. Removed once the full randoms are
        built and vetoed. Give both or neither: masking one side only is an angular selection
        the randoms cannot describe.
    write_all_randoms : bool, default=True
        Whether to write each random catalog whole (``{name}_{i}_clustering.ran.h5``) besides its two galactic caps, which hold
        the same rows; without it, only the caps: half the random catalogs written, which were most of the cost of a random.
    defer_randoms : str, Path, default=None
        With full randoms (the survey's dupran catalogs, ``full_randoms``), an HDF5 file (:func:`write_context`) to save what the randoms but the first need of this
        mock (the clustering data, the n(z) weights of each cap, the locations it gave a higher priority...) instead of making them:
        :func:`run_deferred_randoms` then makes them for many mocks at once, each random catalog of the survey read once for all.
        The data catalogs and the first random are made and written as without it.
    """
    if (mask_targetid is None) != (mask_random_targetid is None):
        raise ValueError('give mask_targetid and mask_random_targetid together')
    if mask_random_targetid is not None and len(mask_random_targetid) != len(randoms):
        raise ValueError('mask_random_targetid needs one array per random catalog')
    maxp = get_max_priority(tracer, notqso=notqso)
    if bits is None:
        bits = get_mask_bits(tracer)
    if custom_masks is None:
        custom_masks = get_custom_masks(tracer)
    maps_north, maps_south = hpmaps if hpmaps is not None else (None, None)
    zmin, zmax = zrange if zrange is not None else get_redshift_range(tracer)
    p0, dz = get_fkp_p0(tracer)
    if name is None:
        name = tracer + ('notqso' if notqso else '')
    if subsample is None:
        subsample, zsplit = SUBSAMPLE.get((tracer[:3], survey), (None, None))
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    # Passing `data` as a callable is what lets the combined potential assignments go once the
    # full catalog is built: an array passed in stays alive in the caller's frame for the whole run.
    full = make_vetoed_full_data(data, assignments, tracer, notqso=notqso, targets=targets,
                                 good_tilelocid=good_tilelocid, hpmaps=hpmaps, bits=bits,
                                 custom_masks=custom_masks, mask_targetid=mask_targetid, fracz_mode=fracz_mode)
    # the target catalog (or the function reading it) has done its work: not held through the randoms
    targets = None
    del data
    if write_full and output_dir is not None:
        write_full_data(full, output_dir, tracer, notqso=notqso, completeness=completeness)
    frac_tlobs = get_frac_tlobs(full)

    logger.info('--- {}: clustering data ---'.format(tracer))
    clustering = make_clustering_data(full, tracer, zmin=zmin, zmax=zmax,
                                      completeness=completeness, nbits=nbits,
                                      subsample=subsample, zsplit=zsplit, seed=seed,
                                      columns=columns, data_selection=data_selection)

    # the randoms read the full catalog only to fill the tile completeness of the sets of tiles the data lacks with its mean per
    # NTILE (missing_frac_tlobs='ntile'): only those two columns are kept for them, the catalog itself released (gigabytes for ELG)
    full_for_randoms = full[['NTILE', 'FRAC_TLOBS_TILES']].copy() if missing_frac_tlobs == 'ntile' else None
    del full
    _context.clear()
    _context.update(randoms=randoms, full_randoms=full_randoms, random_imaging=random_imaging, random_tiles=random_tiles,
                    tracer=tracer,
                    notqso=notqso, good_tilelocid=good_tilelocid, maxp=maxp, bits=bits, custom_masks=custom_masks,
                    maps_north=maps_north, maps_south=maps_south, frac_tlobs=frac_tlobs,
                    missing_frac_tlobs=missing_frac_tlobs, full=full_for_randoms, clustering=clustering,
                    completeness=completeness, zmin=zmin, dz=dz, p0=p0, name=name,
                    output_dir=output_dir, keep=True, caps=None, write_all_randoms=write_all_randoms,
                    mask_random_targetid=mask_random_targetid)

    # The first random catalog is built here, because the number density and the completeness
    # per number of tiles come from it and every other catalog needs them. The rest are then
    # built and finished inside their own worker, which never sends the catalog back: at a few
    # gigabytes apiece, returning them through a pipe is what a pool is worst at.
    logger.info('--- {}: random 0 ---'.format(tracer))
    indices = list(range(len(randoms)))
    _, first, _ = _make_clustering_randoms(0)

    logger.info('--- {}: n(z) ---'.format(tracer))
    ngc_data = get_galactic_cap(clustering['RA'], clustering['DEC'])
    ngc_first = get_galactic_cap(first['RA'], first['DEC'])
    caps, out_data = {}, {'ALL': clustering}
    for cap, select_data, select_random in [('NGC', ngc_data, ngc_first),
                                            ('SGC', ~ngc_data, ~ngc_first)]:
        sub_data, sub_random = clustering[select_data], first[select_random]
        nz, area = compute_nz(sub_data, sub_random, zmin, zmax, dz=dz,
                              completeness=completeness)
        weight_ntile, completeness_ntile = compute_completeness_per_ntile(
            sub_data, randoms=sub_random, completeness=completeness)
        caps[cap] = (nz[3], weight_ntile, completeness_ntile)
        out_data[cap] = add_nz_weights(sub_data, nz[3], zmin, dz, p0, weight_ntile,
                                       completeness_ntile, completeness=completeness)
        if output_dir is not None:
            write_nz(Path(output_dir) / '{}_{}_nz.txt'.format(name, cap), nz,
                     area=len(sub_random) / 2500., effective_area=area)
    _context.update(caps=caps, keep=keep)

    if defer_randoms is not None:
        if not full_randoms:
            raise ValueError('defer_randoms needs the dupran randoms (full_randoms)')
        import inspect
        from .combine import dupran_bad_tilelocid
        array, split, writes = _finish_random(0, first)
        del first, array, split
        # what _make_clustering_randoms and _finish_random read of the context, with the dupran randoms, for run_deferred_randoms; the
        # clustering data with only what the randoms take of it (make_clustering_randoms): ~10 times smaller for ELG
        keys = ['full_randoms', 'tracer', 'notqso', 'maxp', 'frac_tlobs', 'missing_frac_tlobs', 'full', 'completeness', 'zmin', 'dz', 'p0',
                'name', 'output_dir', 'keep', 'caps', 'write_all_randoms', 'mask_random_targetid']
        context = {key: _context[key] for key in keys}
        taken = ['RA', 'DEC', 'PHOTSYS', 'TARGETID', 'WEIGHT'] + list(inspect.signature(make_clustering_randoms).parameters['columns'].default)
        context.update(clustering=clustering[[name for name in clustering.colnames if name in taken]], nrandoms=len(randoms),
                       bad_tilelocid=dupran_bad_tilelocid(assignments, maxp))
        write_context(defer_randoms, context)
        if output_dir is not None:
            writes.append((Path(output_dir) / '{}_clustering.dat.h5'.format(name), out_data['ALL']))
            writes += [(Path(output_dir) / '{}_{}_clustering.dat.h5'.format(name, cap), out_data[cap]) for cap in caps]
            write_catalogs(writes, numproc=numproc)
        _context.clear()
        logger.info('--- {}: randoms 1 to {:d} deferred to {} ---'.format(tracer, len(randoms) - 1, defer_randoms))
        return out_data, None

    if numproc_randoms is None: numproc_randoms = numproc
    logger.info('--- {}: randoms 1 to {:d}, numproc={:d} ---'
                .format(tracer, len(randoms) - 1, numproc_randoms))
    writes, results = [], {}
    array, split, todo = _finish_random(0, first)
    results[0], writes = (array, split), writes + todo
    del first
    for i, array, split in fork_map(_make_clustering_randoms, indices[1:], numproc=numproc_randoms):
        results[i] = (array, split)

    # A worker that wrote its own catalog hands back nothing, so those entries stay empty.
    out_randoms = {'ALL': [results[i][0] for i in indices]}
    for cap in caps:
        out_randoms[cap] = [results[i][1][cap] if results[i][1] is not None else None
                            for i in indices]

    if output_dir is not None:
        writes.append((Path(output_dir) / '{}_clustering.dat.h5'.format(name),
                       out_data['ALL']))
        writes += [(Path(output_dir) / '{}_{}_clustering.dat.h5'.format(name, cap),
                    out_data[cap]) for cap in caps]
        write_catalogs(writes, numproc=numproc)
    if not keep:
        out_randoms = {key: [None] * len(indices) for key in out_randoms}
    _context.clear()
    return out_data, out_randoms


#: The format of the clustering catalogs is that of the LSS mock pipeline (DA2/mocks/Holiv3.00): NTILE int8, HDF5 blosc zstd with byte
#: shuffle in 64 kB chunks, the imaging weight column on the data only.
#: Types the columns of the clustering catalogs (data and randoms, {name}[_{cap}][_{i}]_clustering.{dat,ran}.h5) are written as, by
#: write_catalog, the others as they are computed (Z float64, as RA and DEC).
CLUSTERING_DTYPES = {'NTILE': 'i1'}
#: Compression of the clustering catalogs (hdf5plugin.Blosc arguments; None, none), in chunks of CHUNK_BYTES. Level 1 rather than the LSS
#: pipeline's 5: a 16.5 million row random is written in 3.3 s instead of 11.1 s (1.7 s uncompressed), 0.73 GB instead of 0.71 (1.62
#: uncompressed), read in 1.3 s. Reading them needs hdf5plugin imported (this package does).
CLUSTERING_COMPRESSION = dict(cname='zstd', clevel=1, shuffle=1)
CHUNK_BYTES = 65272
#: Whether :func:`write_weights` writes the imaging weight column itself (WEIGHT_IMLIN, WEIGHT_SN) into the random catalogs too, or only
#: into the data (False), the randoms carrying it in WEIGHT_SYS alone, as the LSS mock pipeline (Holi v3) and the LSS LRG randoms do.
RANDOMS_SYSCOL = False
#: Attribute set on a catalog's group while :func:`write_weights` updates it, removed once done: a catalog still carrying it was left
#: half-updated (WEIGHT rescaled, WEIGHT_SYS not, or the reverse) and has to be made again.
UPDATING_ATTR = 'WEIGHTS_UPDATING'


def _dataset_options(column, fn):
    """The h5py create_dataset options of ``column`` of the catalog ``fn``: compressed (CLUSTERING_COMPRESSION) for a clustering catalog."""
    if CLUSTERING_COMPRESSION is None or '_clustering.' not in Path(fn).name or len(column) == 0:
        return {}
    import hdf5plugin
    column = np.asarray(column)
    rows = max(1, min(len(column), CHUNK_BYTES // max(column.dtype.itemsize * int(np.prod(column.shape[1:], dtype='i8')), 1)))
    return dict(chunks=(rows,) + column.shape[1:], **hdf5plugin.Blosc(**CLUSTERING_COMPRESSION))


def write_weights(files, targetid, weights, syscol, numproc=1):
    """
    Put imaging weights into clustering catalogs already written, in place.

    WEIGHT_SYS and ``syscol`` take the weight of each row's data target (a random's is the data object it took its redshift
    from), the previous one where the target has none (a random whose region had no data to draw from); WEIGHT is rescaled to
    match. Only those columns and the row's target are read and written, not the whole catalog, which cost most of the time of
    the imaging weights and a whole random catalog of memory per process. The randoms get ``syscol`` only with
    :data:`RANDOMS_SYSCOL`. A catalog is flagged (:data:`UPDATING_ATTR`) while it is updated, so one left half-updated by a killed
    job is caught.

    Parameters
    ----------
    files : list
        Pairs of a catalog path and the column holding its data target: 'TARGETID' for the data, 'TARGETID_DATA' for the randoms.
    targetid : array
        The data targets with a weight, sorted.
    weights : array
        Their imaging weights.
    syscol : str
        Name of the imaging weight column, e.g. 'WEIGHT_IMLIN' or 'WEIGHT_SN'.
    numproc : int, default=1
        Catalogs updated at a time, in forked processes.
    """
    import h5py

    def write(file):
        """Update the weight columns of one catalog, ``file`` a pair of a path and the data target column."""
        path, key = file
        with h5py.File(str(path), 'r+') as h5file:
            group = h5file['LSS']
            if UPDATING_ATTR in group.attrs:
                raise ValueError('{} was left half-updated by an earlier write of its weights: make it again'.format(path))
            weight, weight_sys, target = group['WEIGHT'][...], group['WEIGHT_SYS'][...], group[key][...]
            index = np.clip(np.searchsorted(targetid, target), 0, len(targetid) - 1)
            found = targetid[index] == target
            new = np.array(weight_sys, dtype='f8')
            new[found] = weights[index[found]]
            columns = {'WEIGHT': weight / weight_sys * new, 'WEIGHT_SYS': new}
            if RANDOMS_SYSCOL or key != 'TARGETID_DATA': columns[syscol] = new
            group.attrs[UPDATING_ATTR] = 1
            for name, value in columns.items():
                if name in group and group[name].dtype == value.dtype and group[name].shape == value.shape:
                    group[name][...] = value
                else:
                    if name in group: del group[name]
                    group.create_dataset(name, data=value, **_dataset_options(value, path))
            del group.attrs[UPDATING_ATTR]

    fork_map(write, files, numproc=numproc)


def write_catalog(array, fn):
    """
    Write one catalog, under the single ``LSS`` group the survey catalogs come as an extension; a clustering catalog in the format
    :data:`CLUSTERING_DTYPES` and :data:`CLUSTERING_COMPRESSION` set.

    HDF5, not FITS: a FITS file holds its numbers the other way round from the machine, so writing one is mostly byte order
    conversion, and measured on a clustering random of nine million rows that is 7.8 s against 1.2 s. HDF5 keeps them native, and
    one dataset per column is what a reader that wants three of twelve columns can take advantage of. The file is written next to
    its destination then renamed, so that a job killed while writing leaves the previous file whole.

    Parameters
    ----------
    array : array
        The catalog; fixed width strings are written as bytes.
    fn : str, Path
        File name; ``_clustering.`` in it marks a clustering catalog.
    """
    import h5py
    from ..tables import encode_unicode
    array = as_table(array)
    dtypes = CLUSTERING_DTYPES if '_clustering.' in Path(fn).name else {}
    tmp_fn = str(fn) + '.tmp'
    with h5py.File(tmp_fn, 'w') as file:
        group = file.create_group('LSS')
        for name in array.colnames:
            column = array[name].value
            if name in dtypes: column = column.astype(dtypes[name])
            # hdf5 has no unicode type, so a fixed width string goes in as bytes. That is what a
            # fits file holds as well, PHOTSYS coming back from one as '1A', so a reader gets the
            # same thing either way.
            if column.dtype.kind == 'U':
                column = encode_unicode(column)
            group.create_dataset(name, data=column, **_dataset_options(column, fn))
    os.replace(tmp_fn, fn)
    logger.info('wrote {} ({:d} rows)'.format(fn, len(array)))


def write_catalogs(writes, numproc=1):
    """
    Write several catalogs (:func:`write_catalog`), ``numproc`` at a time in forked processes, which inherit the catalogs instead
    of having them sent (:func:`~mockfactory.utils.fork_map`).

    Parameters
    ----------
    writes : list
        Pairs of a file name and a catalog.
    numproc : int, default=1
        Catalogs written at a time.
    """
    fork_map(lambda write: write_catalog(write[1], write[0]), writes, numproc=numproc)


#: The columns of slim clustering randoms (:func:`slim_randoms`), those the LSS mock pipeline writes (DA2/mocks/AbacusHF_DR2v2, Holi):
#: the others are recovered at read time (clustering_statistics.tools.expand_randoms), RA, DEC, NTILE and PHOTSYS from the parent
#: randoms by TARGETID (data-dr2-v2: loa-v1 dark_{i}_full_noveto, which the dupran randoms come from), Z and the data weights from
#: the data catalog by TARGETID_DATA.
SLIM_RANDOM_COLUMNS = ('TARGETID', 'TARGETID_DATA', 'WEIGHT', 'NX')


def slim_randoms(fns, columns=SLIM_RANDOM_COLUMNS, numproc=1):
    """
    Rewrite the clustering random catalogs ``fns`` with ``columns`` only (:func:`write_catalog`: next to the file, then renamed),
    ``numproc`` at a time. To run once the catalogs are final: the imaging weights (:func:`write_weights`) read RA, DEC, PHOTSYS and
    WEIGHT_SYS of the randoms. A catalog already slim is left alone; one flagged half-updated (:data:`UPDATING_ATTR`) raises.

    Returns
    -------
    nslimmed : int
        Number of catalogs rewritten.
    """
    import h5py
    from astropy.table import Table

    def slim(fn):
        with h5py.File(fn, 'r') as file:
            group = file['LSS']
            if UPDATING_ATTR in group.attrs:
                raise ValueError('{} was left half-updated by write_weights: make it again'.format(fn))
            if set(group) == set(columns):
                return 0
            missing = [name for name in columns if name not in group]
            if missing:
                raise ValueError('{} has no {}'.format(fn, missing))
            table = Table({name: group[name][...] for name in columns}, copy=False)
        write_catalog(table, fn)
        return 1

    return sum(fork_map(slim, [str(fn) for fn in fns], numproc=numproc))
