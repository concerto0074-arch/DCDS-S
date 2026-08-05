"""
Pure Python bigBed reader — extract BED records from bigBed files
without requiring pyBigWig or bigBedToBed command-line tools.

bigBed format: https://genome.ucsc.edu/goldenPath/help/bigBed.html
Based on the UCSC file format specification.
"""
import struct
import zlib
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import logging

logger = logging.getLogger("loopse")


def read_bigbed_as_bed(bigbed_path: str, chrom: str = None) -> List[Tuple[str, int, int]]:
    """
    Read a bigBed file and return BED records as (chrom, start, end) tuples.
    
    This is a minimal reader that handles the common case of bigBed files
    with standard 3+ column BED format.
    """
    bigbed_path = Path(bigbed_path)
    if not bigbed_path.exists():
        return []

    with open(bigbed_path, 'rb') as f:
        # Read header
        magic = struct.unpack('<I', f.read(4))[0]
        if magic != 0x8789F2EB:  # bigBed magic number
            logger.warning(f"Not a valid bigBed file: {bigbed_path}")
            return []

        version = struct.unpack('<H', f.read(2))[0]
        zoom_levels = struct.unpack('<H', f.read(2))[0]
        chromosome_tree_offset = struct.unpack('<Q', f.read(8))[0]
        full_data_offset = struct.unpack('<Q', f.read(8))[0]
        full_index_offset = struct.unpack('<Q', f.read(8))[0]
        field_count = struct.unpack('<H', f.read(2))[0]
        defined_field_count = struct.unpack('<H', f.read(2))[0]
        auto_sql_offset = struct.unpack('<Q', f.read(8))[0]
        total_summary_offset = struct.unpack('<Q', f.read(8))[0]
        uncompressed_buf_size = struct.unpack('<I', f.read(4))[0]
        reserved = struct.unpack('<I', f.read(4))[0]

        # Read chromosome tree to get chrom sizes
        chrom_sizes = {}
        if chromosome_tree_offset > 0:
            f.seek(chromosome_tree_offset)
            ct_magic = struct.unpack('<I', f.read(4))[0]
            ct_block_size = struct.unpack('<I', f.read(4))[0]
            ct_key_size = struct.unpack('<I', f.read(4))[0]
            ct_val_size = struct.unpack('<I', f.read(4))[0]
            ct_item_count = struct.unpack('<Q', f.read(8))[0]
            
            # Read B+ tree leaf nodes
            _read_chrom_tree(f, chromosome_tree_offset, ct_block_size, ct_key_size, chrom_sizes)

        # Read data using R+ tree index
        records = []
        if full_index_offset > 0 and full_data_offset > 0:
            records = _read_data_indexed(
                f, full_data_offset, full_index_offset,
                chrom, chrom_sizes, uncompressed_buf_size
            )

        return records


def _read_chrom_tree(f, offset, block_size, key_size, chrom_sizes):
    """Read B+ tree chromosome index"""
    f.seek(offset)
    # Read root node
    _read_bp_node(f, block_size, key_size, chrom_sizes)


def _read_bp_node(f, block_size, key_size, chrom_sizes):
    """Recursively read B+ tree nodes"""
    pos = f.tell()
    is_leaf = struct.unpack('B', f.read(1))[0]
    reserved = struct.unpack('B', f.read(1))[0]
    count = struct.unpack('<H', f.read(2))[0]

    if is_leaf:
        for _ in range(count):
            key = f.read(key_size).rstrip(b'\x00').decode('ascii', errors='ignore')
            chrom_id = struct.unpack('<I', f.read(4))[0]
            chrom_size = struct.unpack('<I', f.read(4))[0]
            chrom_sizes[key] = (chrom_id, chrom_size)
    else:
        children = []
        for _ in range(count):
            key = f.read(key_size).rstrip(b'\x00').decode('ascii', errors='ignore')
            child_offset = struct.unpack('<Q', f.read(8))[0]
            children.append(child_offset)
        
        for child_offset in children:
            f.seek(child_offset)
            _read_bp_node(f, block_size, key_size, chrom_sizes)


def _read_data_indexed(f, data_offset, index_offset, target_chrom, chrom_sizes, buf_size):
    """Read data using R+ tree index"""
    # Build chrom name -> id mapping
    chrom_to_id = {name: info[0] for name, info in chrom_sizes.items()}
    target_id = chrom_to_id.get(target_chrom) if target_chrom else None

    records = []
    _read_rp_tree(f, index_offset, data_offset, target_id, chrom_sizes, buf_size, records)
    
    # Convert chrom_id back to chrom name
    id_to_chrom = {info[0]: name for name, info in chrom_sizes.items()}
    result = []
    for chrom_id, start, end in records:
        name = id_to_chrom.get(chrom_id, f"chr{chrom_id}")
        if target_chrom is None or name == target_chrom:
            result.append((name, start, end))
    
    return result


def _read_rp_tree(f, offset, data_offset, target_chrom_id, chrom_sizes, buf_size, records):
    """Recursively read R+ tree nodes"""
    f.seek(offset)
    is_leaf = struct.unpack('B', f.read(1))[0]
    reserved = struct.unpack('B', f.read(1))[0]
    count = struct.unpack('<H', f.read(2))[0]

    if is_leaf:
        for _ in range(count):
            chrom_id = struct.unpack('<I', f.read(4))[0]
            start = struct.unpack('<I', f.read(4))[0]
            end = struct.unpack('<I', f.read(4))[0]
            # R+ tree leaf: dataOffset (8 bytes) + dataSize (8 bytes) per UCSC spec
            data_offset_leaf = struct.unpack('<Q', f.read(8))[0]
            data_size = struct.unpack('<Q', f.read(8))[0]

            if target_chrom_id is not None and chrom_id != target_chrom_id:
                continue

            # Read and decompress data block
            f_leaf = f.tell()  # save position
            try:
                f.seek(data_offset_leaf)
                compressed_data = f.read(min(data_size, 10 * 1024 * 1024))  # cap at 10MB
            except (OSError, ValueError):
                f.seek(f_leaf)
                continue
            f.seek(f_leaf)  # restore position

            try:
                if buf_size > 0:
                    decompressed = zlib.decompress(compressed_data)
                else:
                    decompressed = compressed_data
            except zlib.error:
                decompressed = compressed_data

            # Parse BED records from decompressed data
            _parse_bed_records(decompressed, chrom_id, records)
    else:
        children = []
        for _ in range(count):
            chrom_id = struct.unpack('<I', f.read(4))[0]
            start = struct.unpack('<I', f.read(4))[0]
            end = struct.unpack('<I', f.read(4))[0]
            child_offset = struct.unpack('<Q', f.read(8))[0]
            
            if target_chrom_id is not None and chrom_id != target_chrom_id:
                continue
            
            children.append(child_offset)
        
        for child_offset in children:
            _read_rp_tree(f, child_offset, data_offset, target_chrom_id, chrom_sizes, buf_size, records)


def _parse_bed_records(data, chrom_id, records):
    """Parse BED records from decompressed bigBed data block"""
    offset = 0
    while offset < len(data):
        if offset + 12 > len(data):
            break
        start = struct.unpack('<I', data[offset:offset+4])[0]
        end = struct.unpack('<I', data[offset+4:offset+8])[0]
        rest_len = struct.unpack('<I', data[offset+8:offset+12])[0]
        offset += 12
        if offset + rest_len > len(data):
            break
        # Skip the rest of the BED fields
        offset += rest_len
        records.append((chrom_id, start, end))


def bigbed_to_signal(bigbed_path: str, chrom: str, n_bins: int,
                     resolution: int, bin_offset: int = 0) -> Optional[np.ndarray]:
    """
    Convert bigBed peaks to a 1D signal track for visualization.
    
    Returns normalized [0, 1] signal array of length n_bins,
    or None if the file cannot be read.
    """
    try:
        records = read_bigbed_as_bed(bigbed_path, chrom=chrom)
        if not records:
            logger.debug(f"No records found for {chrom} in {bigbed_path}")
            return None

        track = np.zeros(n_bins, dtype=np.float64)
        for _, start, end in records:
            bin_start = int((start - bin_offset) / resolution)
            bin_end = int((end - bin_offset) / resolution)
            for b in range(max(0, bin_start), min(n_bins, bin_end + 1)):
                track[b] += 1.0

        if track.max() > 0:
            track = track / track.max()
        
        logger.info(f"Loaded bigBed track (pure Python): {Path(bigbed_path).name}, "
                     f"chrom={chrom}, peaks={len(records)}, max={track.max():.3f}")
        return track

    except Exception as e:
        logger.debug(f"Cannot read bigBed {bigbed_path}: {e}")
        return None
