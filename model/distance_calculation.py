# -*- coding: utf-8 -*-

import numpy as np


def dis_sta(sta_lat, sta_lon, radius=6371.0088, dtype=np.float32):
    """
    Calculate the distance matrix for all pairs of grid points/stations

    Parameters
    ----------
    sta_lat : array-like
        Latitude array, unit: degrees
    sta_lon : array-like
        Longitude array, unit: degrees
    radius : float
        The radius of the Earth, default value: 6371.0088 km
    dtype : np.dtype
        Output data type, default is float32

    Returns
    -------
    dist : ndarray, shape = (N, N)
        Pairwise distance matrix, unit: km
    """

    sta_lat = np.asarray(sta_lat, dtype=np.float64).ravel()
    sta_lon = np.asarray(sta_lon, dtype=np.float64).ravel()

    lat = np.deg2rad(sta_lat)
    lon = np.deg2rad(sta_lon)

    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None, :])
        * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)
    dist = 2.0 * radius * np.arcsin(np.sqrt(a))

    return dist.astype(dtype)


def dis_src(sta_lat, sta_lon, src_lat, src_lon, src_depth, radius=6371.0088, dtype=np.float32):
    """
    Calculate the epicenter distance from the observation point/station to the earthquake source

    Parameters
    ----------
    sta_lat : array-like
        Latitude array of stations, unit: degrees
    sta_lon : array-like
        Longitude array of stations, unit: degrees
    src_lat : float
        Latitude of the source, unit: degrees
    src_lon : float
        Longitude of the source, unit: degrees
    src_depth : float
        depth of the source, unit: km
    radius : float
        The radius of the Earth, default value: 6371.0088 km
    dtype : np.dtype
        Output data type, default is float32

    Returns
    -------
    dist : ndarray
        The distance from each observation point to the source, unit: km
    """

    sta_lat = np.asarray(sta_lat, dtype=np.float64)
    sta_lon = np.asarray(sta_lon, dtype=np.float64)

    original_shape = sta_lat.shape

    lat = np.deg2rad(sta_lat.ravel())
    lon = np.deg2rad(sta_lon.ravel())

    src_lat_rad = np.deg2rad(src_lat)
    src_lon_rad = np.deg2rad(src_lon)

    dlat = lat - src_lat_rad
    dlon = lon - src_lon_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat) * np.cos(src_lat_rad) * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)
    epi_dist = 2.0 * radius * np.arcsin(np.sqrt(a))
    
    hypo_dist = np.sqrt(epi_dist ** 2 + src_depth ** 2)

    return hypo_dist.reshape(original_shape).astype(dtype)
    
