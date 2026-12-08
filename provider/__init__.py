from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import aiohttp
from music_assistant_models.config_entries import ConfigEntry, ConfigValueType
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    ImageType,
    MediaType,
    ProviderFeature,
    StreamType,
)
from music_assistant_models.media_items import (
    Album,
    Artist,
    AudioFormat,
    MediaItemImage,
    Playlist,
    ProviderMapping,
    SearchResults,
    Track,
)
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant

DEFAULT_HUB_URL = "http://192.168.8.99:5000"
CONF_HUB_URL = "hub_url"

SUPPORTED_FEATURES = {
    ProviderFeature.SEARCH,
    ProviderFeature.ARTIST_ALBUMS,
    ProviderFeature.ARTIST_TOPTRACKS,
}


async def setup(
    mass: MusicAssistant,
    manifest: ProviderManifest,
    config: ProviderConfig,
) -> YTMusicHubGatewayProvider:
    """Initialise la passerelle légère vers YT Music Hub."""
    return YTMusicHubGatewayProvider(mass, manifest, config, SUPPORTED_FEATURES)


class YTMusicHubGatewayProvider(MusicProvider):
    """Passerelle légère Music Assistant -> service Ubuntu YT Music Hub."""

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
        supported_features: set[ProviderFeature],
    ) -> None:
        super().__init__(mass, manifest, config, supported_features)
        self._session: aiohttp.ClientSession | None = None
        self._sync_task: asyncio.Task[None] | None = None
        self._protected_ids: set[str] = set()
        self._disliked_ids: set[str] = set()

    @property
    def hub_url(self) -> str:
        raw = str(self.config.get_value(CONF_HUB_URL) or DEFAULT_HUB_URL).strip()
        return raw.rstrip("/")

    async def handle_async_init(self) -> None:
        """Démarre la session HTTP et la boucle de synchronisation symétrique."""
        timeout = aiohttp.ClientTimeout(total=20, connect=5)
        self._session = aiohttp.ClientSession(timeout=timeout)
        self._sync_task = asyncio.create_task(self._periodic_library_sync())

    async def unload(self, is_removed: bool = False) -> None:
        """Nettoie les tâches et la session HTTP au déchargement."""
        if self._sync_task and not self._sync_task.done():
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass
        if self._session and not self._session.closed:
            await self._session.close()
        await super().unload(is_removed)

    async def get_config_entries(
        self,
        action: str | None = None,
        values: dict[str, ConfigValueType] | None = None,
    ) -> tuple[ConfigEntry, ...]:
        """Configuration de l'URL du serveur Ubuntu."""
        return (
            ConfigEntry(
                key=CONF_HUB_URL,
                type=ConfigEntryType.STRING,
                label="URL du serveur YT Music Hub (Ubuntu)",
                default_value=DEFAULT_HUB_URL,
                required=True,
            ),
        )

    async def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=20, connect=5)
            )
        url = f"{self.hub_url}{path}"
        try:
            async with self._session.get(url, params=params) as resp:
                if resp.status == 204 or resp.status >= 400:
                    return None
                return await resp.json(content_type=None)
        except Exception:
            return None

    async def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=20, connect=5)
            )
        url = f"{self.hub_url}{path}"
        try:
            async with self._session.post(url, json=payload) as resp:
                if resp.status == 204 or resp.status >= 400:
                    return None
                return await resp.json(content_type=None)
        except Exception:
            return None

    # --- SYNCHRONISATION SYMÉTRIQUE BIBLIOTHÈQUE / DISLIKES ---
    def _collect_library_and_dislikes(self) -> tuple[list[str], list[str]]:
        """Collecte les IDs de morceaux dans la bibliothèque/favoris MA et ceux exclus/disliked."""
        in_library: set[str] = set()
        disliked: set[str] = set()

        music_ctrl = getattr(self.mass, "music", None)
        tracks_ctrl = getattr(music_ctrl, "tracks", None) if music_ctrl else None

        if tracks_ctrl is not None:
            for attr_name in ("library_items", "_library_items", "items"):
                container = getattr(tracks_ctrl, attr_name, None)
                if isinstance(container, dict):
                    iterable = container.values()
                elif isinstance(container, (list, set, tuple)):
                    iterable = container
                else:
                    continue

                for item in iterable:
                    vid = self._extract_own_video_id(item)
                    if not vid:
                        continue
                    is_fav = bool(getattr(item, "favorite", False))
                    is_in_lib = bool(getattr(item, "in_library", True))
                    # Si explicitement marqué non favori ou exclu, on le signale
                    if is_fav or is_in_lib:
                        in_library.add(vid)

        return sorted(in_library), sorted(disliked)

    def _extract_own_video_id(self, item: Any) -> str | None:
        if item is None:
            return None
        if getattr(item, "provider", None) == self.instance_id and getattr(item, "item_id", None):
            return str(item.item_id)
        mappings = getattr(item, "provider_mappings", None) or ()
        for m in mappings:
            if getattr(m, "provider_instance", None) == self.instance_id and getattr(m, "item_id", None):
                return str(m.item_id)
        return None

    async def sync_library_state(self) -> None:
        """Envoie l'état bibliothèque/dislikes à Ubuntu et récupère les IDs protégés."""
        in_library, disliked = self._collect_library_and_dislikes()
        res = await self._post_json(
            "/library/sync",
            {
                "in_library": in_library,
                "disliked": disliked,
            },
        )
        if isinstance(res, dict):
            self._protected_ids = {str(x) for x in (res.get("protected_ids") or []) if x}
            self._disliked_ids = {str(x) for x in (res.get("disliked_ids") or []) if x}

    async def _periodic_library_sync(self) -> None:
        await asyncio.sleep(5)
        while True:
            try:
                await self.sync_library_state()
            except Exception:
                pass
            await asyncio.sleep(120)

    # --- HELPERS MODÈLES MUSIC ASSISTANT ---
    def _mapping(self, item_id: str) -> set[ProviderMapping]:
        return {
            ProviderMapping(
                item_id=str(item_id),
                provider_domain=self.domain,
                provider_instance=self.instance_id,
            )
        }

    def _images(self, thumb_url: str | None) -> list[MediaItemImage]:
        if thumb_url:
            return [
                MediaItemImage(
                    type=ImageType.THUMB,
                    path=str(thumb_url),
                    provider=self.instance_id,
                    remotely_accessible=True,
                )
            ]
        return []

    def _parse_artist(self, name: str | None, thumb_url: str | None = None) -> Artist:
        clean_name = (name or "Artiste inconnu").strip()
        art = Artist(
            item_id=clean_name,
            provider=self.instance_id,
            name=clean_name,
            provider_mappings=self._mapping(clean_name),
        )
        imgs = self._images(thumb_url)
        if imgs:
            art.metadata.images = imgs
        return art

    def _parse_track(self, raw: dict[str, Any], fallback_artist: str = "Artiste inconnu") -> Track | None:
        vid = str(raw.get("video_id") or "").strip()
        if not vid:
            return None
        title = str(raw.get("title") or "Titre inconnu").strip()
        duration = float(raw.get("duration") or 0.0)
        if duration <= 0:
            duration = 0.0

        artists_raw = raw.get("artists") or []
        artists: list[Artist] = []
        for a in artists_raw:
            if isinstance(a, dict) and a.get("name"):
                artists.append(self._parse_artist(str(a["name"])))
        if not artists:
            artists.append(self._parse_artist(fallback_artist))

        track = Track(
            item_id=vid,
            provider=self.instance_id,
            name=title,
            duration=duration,
            provider_mappings=self._mapping(vid),
        )
        track.artists = artists
        imgs = self._images(raw.get("thumbnail"))
        if imgs:
            track.metadata.images = imgs
        return track

    # --- CATALOGUE DÉLÉGUÉ AU SERVEUR UBUNTU ---
    async def search(
        self,
        search_query: str,
        media_types: list[MediaType] | None = None,
        limit: int = 25,
    ) -> SearchResults:
        types = set(
            media_types
            or [MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK, MediaType.PLAYLIST]
        )
        type_map = {
            MediaType.ARTIST: "artist",
            MediaType.ALBUM: "album",
            MediaType.TRACK: "track",
            MediaType.PLAYLIST: "playlist",
        }
        requested = [type_map[t] for t in types if t in type_map]
        if not requested:
            requested = ["artist", "album", "track", "playlist"]

        data = await self._get_json(
            "/search",
            params={
                "q": search_query,
                "types": ",".join(requested),
                "limit": limit,
            },
        )
        if not isinstance(data, dict):
            return SearchResults()

        artists: list[Artist] = []
        for item in data.get("artists") or []:
            if isinstance(item, dict) and item.get("name"):
                artists.append(self._parse_artist(str(item["name"]), item.get("thumbnail")))

        albums: list[Album] = []
        for item in data.get("albums") or []:
            if not isinstance(item, dict):
                continue
            bid = str(item.get("browse_id") or "").strip()
            title = str(item.get("title") or "").strip()
            if bid and title:
                alb = Album(
                    item_id=bid,
                    provider=self.instance_id,
                    name=title,
                    provider_mappings=self._mapping(bid),
                )
                if item.get("artist"):
                    alb.artists = [self._parse_artist(str(item["artist"]))]
                imgs = self._images(item.get("thumbnail"))
                if imgs:
                    alb.metadata.images = imgs
                albums.append(alb)

        tracks: list[Track] = []
        for item in data.get("tracks") or []:
            if isinstance(item, dict):
                parsed = self._parse_track(item)
                if parsed:
                    tracks.append(parsed)

        playlists: list[Playlist] = []
        for item in data.get("playlists") or []:
            if not isinstance(item, dict):
                continue
            bid = str(item.get("browse_id") or "").strip()
            title = str(item.get("title") or "").strip()
            if bid and title:
                pl = Playlist(
                    item_id=bid,
                    provider=self.instance_id,
                    name=title,
                    provider_mappings=self._mapping(bid),
                )
                imgs = self._images(item.get("thumbnail"))
                if imgs:
                    pl.metadata.images = imgs
                playlists.append(pl)

        return SearchResults(artists=artists, albums=albums, tracks=tracks, playlists=playlists)

    async def get_artist(self, prov_artist_id: str) -> Artist:
        data = await self._get_json(f"/artist/{quote(str(prov_artist_id), safe='')}")
        if isinstance(data, dict) and data.get("name"):
            art = self._parse_artist(str(data["name"]), data.get("thumbnail"))
            desc = data.get("description")
            if isinstance(desc, str) and desc.strip():
                art.metadata.description = desc.strip()
            return art
        return self._parse_artist(prov_artist_id)

    async def get_artist_albums(self, prov_artist_id: str) -> list[Album]:
        data = await self._get_json(f"/artist/{quote(str(prov_artist_id), safe='')}/albums")
        if not isinstance(data, list):
            return []
        albums: list[Album] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            bid = str(item.get("browse_id") or "").strip()
            title = str(item.get("title") or "").strip()
            if bid and title:
                alb = Album(
                    item_id=bid,
                    provider=self.instance_id,
                    name=title,
                    provider_mappings=self._mapping(bid),
                )
                if item.get("artist"):
                    alb.artists = [self._parse_artist(str(item["artist"]))]
                imgs = self._images(item.get("thumbnail"))
                if imgs:
                    alb.metadata.images = imgs
                albums.append(alb)
        return albums

    async def get_artist_toptracks(self, prov_artist_id: str) -> list[Track]:
        data = await self._get_json(f"/artist/{quote(str(prov_artist_id), safe='')}/toptracks")
        if not isinstance(data, list):
            return []
        tracks: list[Track] = []
        for item in data:
            if isinstance(item, dict):
                parsed = self._parse_track(item, fallback_artist=prov_artist_id)
                if parsed:
                    tracks.append(parsed)
        return tracks

    async def get_album(self, prov_album_id: str) -> Album:
        data = await self._get_json(f"/album/{quote(str(prov_album_id), safe='')}")
        if isinstance(data, dict) and data.get("title"):
            alb = Album(
                item_id=str(prov_album_id),
                provider=self.instance_id,
                name=str(data["title"]),
                provider_mappings=self._mapping(str(prov_album_id)),
            )
            if data.get("artist"):
                alb.artists = [self._parse_artist(str(data["artist"]))]
            imgs = self._images(data.get("thumbnail"))
            if imgs:
                alb.metadata.images = imgs
            return alb
        return Album(
            item_id=str(prov_album_id),
            provider=self.instance_id,
            name="Album",
            provider_mappings=self._mapping(str(prov_album_id)),
        )

    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        data = await self._get_json(f"/album/{quote(str(prov_album_id), safe='')}/tracks")
        if not isinstance(data, list):
            return []
        tracks: list[Track] = []
        for item in data:
            if isinstance(item, dict):
                parsed = self._parse_track(item)
                if parsed:
                    tracks.append(parsed)
        return tracks

    async def get_playlist(self, prov_playlist_id: str) -> Playlist:
        data = await self._get_json(f"/playlist/{quote(str(prov_playlist_id), safe='')}")
        if isinstance(data, dict) and data.get("title"):
            pl = Playlist(
                item_id=str(prov_playlist_id),
                provider=self.instance_id,
                name=str(data["title"]),
                provider_mappings=self._mapping(str(prov_playlist_id)),
            )
            imgs = self._images(data.get("thumbnail"))
            if imgs:
                pl.metadata.images = imgs
            return pl
        return Playlist(
            item_id=str(prov_playlist_id),
            provider=self.instance_id,
            name="Playlist",
            provider_mappings=self._mapping(str(prov_playlist_id)),
        )

    async def get_playlist_tracks(self, prov_playlist_id: str) -> list[Track]:
        data = await self._get_json(f"/playlist/{quote(str(prov_playlist_id), safe='')}/tracks")
        if not isinstance(data, list):
            return []
        tracks: list[Track] = []
        for item in data:
            if isinstance(item, dict):
                parsed = self._parse_track(item)
                if parsed:
                    tracks.append(parsed)
        return tracks

    async def get_track(self, prov_track_id: str) -> Track:
        data = await self._get_json(f"/track/{quote(str(prov_track_id), safe='')}")
        if isinstance(data, dict):
            parsed = self._parse_track(data)
            if parsed:
                return parsed
        return Track(
            item_id=str(prov_track_id),
            provider=self.instance_id,
            name=f"Titre {prov_track_id}",
            duration=0.0,
            provider_mappings=self._mapping(str(prov_track_id)),
        )

    # --- STREAMING FLAC DÉLÉGUÉ À UBUNTU ---
    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """Retourne les détails du flux FLAC avec can_seek adapté à l'état du fichier sur Ubuntu."""
        vid = str(item_id).strip()
        encoded_vid = quote(vid, safe="")

        duration = 0.0
        meta = await self._get_json(f"/track/{encoded_vid}")
        if isinstance(meta, dict):
            duration = float(meta.get("duration") or 0.0)

        # Déclenche une synchro non bloquante de la bibliothèque/dislikes
        asyncio.create_task(self.sync_library_state())

        # Vérifie si le fichier FLAC complet est déjà prêt (jusqu'à 4s d'attente si téléchargement actif)
        is_ready = False
        for _ in range(8):
            status_data = await self._get_json(f"/track/{encoded_vid}/status")
            if isinstance(status_data, dict) and status_data.get("ready"):
                is_ready = True
                break
            if isinstance(status_data, dict) and not status_data.get("downloading"):
                break
            await asyncio.sleep(0.5)

        stream_url = f"{self.hub_url}/stream/{encoded_vid}"
        return StreamDetails(
            provider=self.instance_id,
            item_id=vid,
            audio_format=AudioFormat(
                content_type=ContentType.FLAC,
                sample_rate=44100,
                bit_rate=1000,
                channels=2,
            ),
            stream_type=StreamType.HTTP,
            path=stream_url,
            duration=duration,
            can_seek=is_ready,
        )
