using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Text;
using System.Threading;
using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace IsmoLink
{
    /// <summary>
    /// Client-side only: reads game state and sends it to the Ismo bot over
    /// localhost. Changes nothing in the game and sends nothing to other players.
    /// </summary>
    [BepInPlugin("ismo.voidcrew.link", "Ismo Link", "1.2.0")]
    public class Plugin : BaseUnityPlugin
    {
        internal static ManualLogSource Log;
        internal static ConfigEntry<string> Url;
        internal static ConfigEntry<string> AgentUrl;

        void Awake()
        {
            Log = Logger;
            Url = Config.Bind("General", "Url", "http://127.0.0.1:8765/event",
                "Where to POST game events (the Ismo bot). Empty = don't send (e.g. on the AI's second PC).");
            AgentUrl = Config.Bind("General", "AgentUrl", "http://127.0.0.1:8766/telemetry",
                "Where to POST player position/stations (the AI agent on this PC). Empty = off.");
            Sender.Start();

            var harmony = new Harmony("ismo.voidcrew.link");
            Hooks.Apply(harmony);

            // Own hidden object for polling: survives scene loads.
            var go = new GameObject("IsmoLinkPoller");
            DontDestroyOnLoad(go);
            go.hideFlags = HideFlags.HideAndDontSave;
            go.AddComponent<Poller>();
            go.AddComponent<Telemetry>();

            Log.LogInfo("Ismo Link loaded, sending to " + Url.Value);
            Sender.Send(Json.Obj("type", "mod_loaded"));
        }
    }

    /// <summary>Already-built JSON (array/object) to embed as a value in Json.Obj.</summary>
    internal class RawJson
    {
        public readonly string Text;
        public RawJson(string text) { Text = text; }
        public static RawJson Array(IEnumerable<string> items) => new RawJson("[" + string.Join(",", items) + "]");
        public static RawJson Vec(Vector3 v) =>
            new RawJson("[" + string.Join(",", new[] { v.x, v.y, v.z }.Select(f => f.ToString("0.###", CultureInfo.InvariantCulture))) + "]");
    }

    /// <summary>Tiny JSON builder (string/number/bool values, RawJson for nested).</summary>
    internal static class Json
    {
        public static string Obj(params object[] kv)
        {
            var sb = new StringBuilder("{");
            for (int i = 0; i + 1 < kv.Length; i += 2)
            {
                if (i > 0) sb.Append(',');
                sb.Append(Str(kv[i].ToString())).Append(':');
                object v = kv[i + 1];
                if (v == null) sb.Append("null");
                else if (v is RawJson raw) sb.Append(raw.Text);
                else if (v is bool b) sb.Append(b ? "true" : "false");
                else if (v is int || v is long) sb.Append(Convert.ToString(v, CultureInfo.InvariantCulture));
                else if (v is float || v is double) sb.Append(Convert.ToDouble(v).ToString("0.###", CultureInfo.InvariantCulture));
                else sb.Append(Str(v.ToString()));
            }
            return sb.Append('}').ToString();
        }

        static string Str(string s)
        {
            var sb = new StringBuilder("\"");
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': break;
                    default:
                        if (c < ' ') sb.Append(' ');
                        else sb.Append(c);
                        break;
                }
            }
            return sb.Append('"').ToString();
        }
    }

    /// <summary>Background thread that POSTs events; the game thread never waits on the network.</summary>
    internal static class Sender
    {
        // One queue + thread per destination, so a slow/missing agent never delays bot events.
        static readonly Channel events = new Channel(() => Plugin.Url.Value, "IsmoLinkSender");
        static readonly Channel agent = new Channel(() => Plugin.AgentUrl.Value, "IsmoLinkAgent", Telemetry.OnAgentReply);

        public static void Start()
        {
            events.Start();
            agent.Start();
        }

        /// <summary>Game event for the Ismo bot.</summary>
        public static void Send(string json) => events.Send(json);

        /// <summary>Telemetry for the local AI agent.</summary>
        public static void SendAgent(string json) => agent.Send(json);
    }

    internal class Channel
    {
        readonly BlockingCollection<string> queue = new BlockingCollection<string>(100);
        readonly Func<string> url;
        readonly string name;
        readonly Action<string> onReply;
        DateTime quietUntil = DateTime.MinValue;

        public Channel(Func<string> url, string name, Action<string> onReply = null)
        {
            this.url = url; this.name = name; this.onReply = onReply;
        }

        public void Start()
        {
            var t = new Thread(Run) { IsBackground = true, Name = name };
            t.Start();
        }

        public void Send(string json)
        {
            if (string.IsNullOrEmpty(url())) return;
            queue.TryAdd(json); // drop if the receiver is unreachable and the queue is full
        }

        void Run()
        {
            foreach (var json in queue.GetConsumingEnumerable())
            {
                if (DateTime.UtcNow < quietUntil) continue; // receiver not running: don't spam
                try
                {
                    var req = (HttpWebRequest)WebRequest.Create(url());
                    req.Method = "POST";
                    req.ContentType = "application/json";
                    req.Timeout = 2000;
                    byte[] body = Encoding.UTF8.GetBytes(json);
                    req.ContentLength = body.Length;
                    using (var s = req.GetRequestStream()) s.Write(body, 0, body.Length);
                    using (var resp = req.GetResponse())
                    {
                        if (onReply != null)
                            using (var r = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                                onReply(r.ReadToEnd());
                    }
                }
                catch (Exception)
                {
                    quietUntil = DateTime.UtcNow.AddSeconds(5);
                }
            }
        }
    }

    /// <summary>
    /// Reflection helpers: game types are found by name, never referenced.
    /// Lookups are cached: finding a type by name can scan every loaded assembly,
    /// and this runs on the game's main thread many times a second.
    /// </summary>
    internal static class G
    {
        static readonly Dictionary<string, Type> types = new Dictionary<string, Type>();
        static readonly Dictionary<(Type, string), Func<object, object>> getters =
            new Dictionary<(Type, string), Func<object, object>>();

        public static Type TypeByName(string name)
        {
            if (!types.TryGetValue(name, out var t))
                types[name] = t = AccessTools.TypeByName(name);   // null is cached too
            return t;
        }

        /// <summary>Field or property reader for a type (incl. private/base members), cached; null if none.</summary>
        static Func<object, object> Getter(Type type, string member)
        {
            var key = (type, member);
            if (getters.TryGetValue(key, out var g)) return g;
            g = null;
            var f = AccessTools.Field(type, member);
            if (f != null) g = o => f.GetValue(o);
            else
            {
                var p = AccessTools.Property(type, member);
                var getter = p?.GetGetMethod(true);
                if (getter != null) g = o => getter.Invoke(o, null);
            }
            getters[key] = g;
            return g;
        }

        public static object Get(object o, string member)
        {
            if (o == null) return null;
            try { return Getter(o.GetType(), member)?.Invoke(o); }
            catch (Exception) { return null; }
        }

        public static object Static(string typeName, string member)
        {
            var type = TypeByName(typeName);
            if (type == null) return null;
            try { return Getter(type, member)?.Invoke(null); }
            catch (Exception) { return null; }
        }

        public static float F(object v, float fallback = -1f)
        {
            try { return v == null ? fallback : Convert.ToSingle(v, CultureInfo.InvariantCulture); }
            catch (Exception) { return fallback; }
        }

        public static string Name(object o)
        {
            if (o == null) return "";
            if (o is Component c && c) return c.gameObject.name.Replace("(Clone)", "").Trim();
            return o.ToString();
        }
    }

    /// <summary>Harmony hooks for one-off events.</summary>
    internal static class Hooks
    {
        public static void Apply(Harmony h)
        {
            Patch(h, "PlayerShipDeathSequence", "OnPlayerShipDeathInitiated", nameof(ShipDestroyed));
            Patch(h, "CG.Game.Player.Player", "Die", nameof(PlayerDied));
            Patch(h, "CG.Game.Player.Player", "NetworkNotifyDeath", nameof(PlayerDied));
            Patch(h, "CG.Game.Scenarios.Objective", "SetState", nameof(ObjectiveState));
            Patch(h, "Gameplay.NPC.AI.HpDrivenBossSignalResolver", "OnPhaseChanged", nameof(BossPhase));
            Patch(h, "PlayerMetricKillEnemyLocal", "OnSpaceObjectDestroyed", nameof(EnemyKilled));
            // Anything that drops loot when it dies (enemy ships, drones...): the
            // reliable kill signal. The metric hook above only runs in some modes.
            Patch(h, "Gameplay.Loot.LootOnDeathDropper", "OrbitObjectDestroyed", nameof(LootDropperKilled));
            // The ship's own alert system (speaker announcements + log messages).
            Patch(h, "CG.Ship.Status.AbstractShipStatusEvent", "Fire", nameof(ShipAlert));
            // Ship log lines shown in chat (Death / Destruction / Information).
            Patch(h, "Gameplay.Chat.TextChat", "OnLogEventSent", nameof(ShipLog));
        }

        static void ShipAlert(object __instance)
        {
            string message = "";
            try { message = Traverse.Create(__instance).Method("GetLogMessage").GetValue<string>() ?? ""; }
            catch (Exception) { }
            string asset = __instance is UnityEngine.Object uo && uo ? uo.name : "";
            Sender.Send(Json.Obj("type", "ship_alert",
                "event", asset,
                "cls", __instance?.GetType().Name ?? "",
                "message", message,
                "priority", G.Get(__instance, "EventPriority")?.ToString() ?? "",
                "log_type", G.Get(__instance, "EventType")?.ToString() ?? ""));
        }

        static void ShipLog(object[] __args)
        {
            object log = __args != null && __args.Length > 0 ? __args[0] : null;
            if (log == null) return;
            Sender.Send(Json.Obj("type", "ship_log",
                "message", G.Get(log, "Message") as string ?? "",
                "log_type", G.Get(log, "EventType")?.ToString() ?? ""));
        }

        static void LootDropperKilled(object[] __args)
        {
            object target = __args != null && __args.Length > 0 ? __args[0] : null;
            ReportKill(target);
        }

        static void Patch(Harmony h, string typeName, string method, string postfix)
        {
            try
            {
                var type = AccessTools.TypeByName(typeName);
                var target = type == null ? null : AccessTools.Method(type, method);
                if (target == null)
                {
                    Plugin.Log.LogWarning($"Hook skipped, not found: {typeName}.{method}");
                    return;
                }
                h.Patch(target, postfix: new HarmonyMethod(typeof(Hooks), postfix));
            }
            catch (Exception e)
            {
                Plugin.Log.LogWarning($"Hook failed: {typeName}.{method}: {e.Message}");
            }
        }

        static void ShipDestroyed()
        {
            Sender.Send(Json.Obj("type", "ship_destroyed"));
        }

        // Die runs on the dying player's own client, NetworkNotifyDeath on the
        // others; dedupe so each death is reported once.
        static readonly Dictionary<string, float> lastDeath = new Dictionary<string, float>();

        static void PlayerDied(object __instance, object[] __args)
        {
            string name = G.Get(__instance, "DisplayName") as string ?? G.Name(__instance);
            float now = Time.realtimeSinceStartup;
            if (lastDeath.TryGetValue(name, out float t) && now - t < 5f) return;
            lastDeath[name] = now;
            string cause = __args != null && __args.Length > 0 && __args[0] != null ? __args[0].ToString() : "";
            Sender.Send(Json.Obj("type", "player_died", "player", name, "cause", cause));
        }

        static void ObjectiveState(object __instance, object[] __args)
        {
            string state = __args != null && __args.Length > 0 && __args[0] != null ? __args[0].ToString() : "";
            if (state != "Started" && state != "Completed" && state != "Failed") return;
            // Readable title: the objective's info header, else its asset's display name.
            string name = G.Get(G.Get(__instance, "ObjectiveInfo"), "HeaderText") as string;
            if (string.IsNullOrEmpty(name)) name = G.Get(G.Get(__instance, "Asset"), "DisplayName") as string;
            Sender.Send(Json.Obj("type", "objective", "state", state, "name", name ?? ""));
        }

        static void BossPhase(object __instance, object[] __args)
        {
            int phase = __args != null && __args.Length > 0 ? Convert.ToInt32(__args[0]) : -1;
            Sender.Send(Json.Obj("type", "boss_phase", "phase", phase, "boss", G.Name(__instance)));
        }

        static void EnemyKilled(object[] __args)
        {
            object target = __args != null && __args.Length > 1 ? __args[1] : null;
            ReportKill(target);
        }

        static float lastKill;
        static void ReportKill(object target)
        {
            float now = Time.realtimeSinceStartup;
            if (now - lastKill < 2f) return;   // both kill hooks can fire for one death
            lastKill = now;
            string name = G.Get(target, "DisplayName") as string;
            if (string.IsNullOrEmpty(name)) name = G.Name(target);
            Sender.Send(Json.Obj("type", "enemy_killed", "target", name));
        }
    }

    /// <summary>Polls ship state twice a second and reports changes.</summary>
    internal class Poller : MonoBehaviour
    {
        static readonly float[] HullThresholds = { 0.75f, 0.5f, 0.25f, 0.1f };

        Type hullType, jumpType, shieldSysType;
        UnityEngine.Object hull, jump, shieldSys;
        // Per shield direction: last reported "down" state, and latest fraction.
        readonly Dictionary<string, bool> shieldDown = new Dictionary<string, bool>();
        readonly Dictionary<string, float> shieldFrac = new Dictionary<string, float>();
        float nextPoll, nextState, nextFind;
        int hullBucket = -1, breaches = -1;
        string jumpState, sector;
        float hullFrac = -1f;

        void Start()
        {
            hullType = AccessTools.TypeByName("CG.Ship.Repair.HullDamageController");
            jumpType = AccessTools.TypeByName("Gameplay.Ship.VoidJump.VoidJumpSystem");
            shieldSysType = AccessTools.TypeByName("CG.Ship.Shield.ShieldSystem");
        }

        /// <summary>The player ship's ShieldSystem: the one in the same hierarchy as the hull controller.</summary>
        UnityEngine.Object FindPlayerShieldSystem()
        {
            if (shieldSysType == null || !hull) return null;
            var hullRoot = ((Component)hull).transform.root;
            foreach (var o in FindObjectsOfType(shieldSysType))
                if (o is Component c && c.transform.root == hullRoot) return o;
            return null;
        }

        /// <summary>Shield down/restored per direction (Front/Right/Rear/Left).</summary>
        void PollShields()
        {
            if (!(G.Get(shieldSys, "_shields") is System.Collections.IEnumerable shields)) return;
            foreach (var s in shields)
            {
                string dir = G.Get(s, "direction")?.ToString();
                float hp = G.F(G.Get(s, "HitPoints")), max = G.F(G.Get(s, "MaxHitPointsValue"));
                if (dir == null || hp < 0 || max <= 0) continue;
                float frac = hp / max;
                shieldFrac[dir] = frac;
                bool wasDown = shieldDown.TryGetValue(dir, out bool d) && d;
                bool known = shieldDown.ContainsKey(dir);
                if (!wasDown && frac < 0.05f)
                {
                    if (known) Sender.Send(Json.Obj("type", "shield_down", "direction", dir));
                    shieldDown[dir] = true;
                }
                else if (wasDown && frac >= 0.6f)
                {
                    Sender.Send(Json.Obj("type", "shield_up", "direction", dir));
                    shieldDown[dir] = false;
                }
                else if (!known) shieldDown[dir] = frac < 0.05f;
            }
        }

        string ShieldSummary()
        {
            var parts = new List<string>();
            foreach (var kv in shieldFrac) parts.Add(kv.Key + ":" + Mathf.RoundToInt(kv.Value * 100));
            return string.Join(",", parts.ToArray());
        }

        void Update()
        {
            if (Time.unscaledTime < nextPoll) return;
            nextPoll = Time.unscaledTime + 0.5f;
            try { Poll(); }
            catch (Exception e) { Plugin.Log.LogDebug("poll: " + e.Message); }
        }

        void Poll()
        {
            if (Time.unscaledTime >= nextFind)
            {
                nextFind = Time.unscaledTime + 3f;
                if (!hull && hullType != null) { hull = FindObjectOfType(hullType); hullBucket = -1; breaches = -1; }
                if (!jump && jumpType != null) { jump = FindObjectOfType(jumpType); jumpState = null; }
                if (!shieldSys && hull) { shieldSys = FindPlayerShieldSystem(); shieldDown.Clear(); shieldFrac.Clear(); }
            }
            if (shieldSys) PollShields();

            // Hull HP: report crossing 75/50/25/10 % going down.
            if (hull)
            {
                hullFrac = G.F(G.Get(G.Get(hull, "_state"), "HpFraction"));
                if (hullFrac >= 0)
                {
                    int bucket = 0;
                    while (bucket < HullThresholds.Length && hullFrac <= HullThresholds[bucket]) bucket++;
                    if (hullBucket >= 0 && bucket > hullBucket)
                        Sender.Send(Json.Obj("type", "hull_low", "hull", hullFrac));
                    hullBucket = bucket;
                }

                int b = CountBreaches();
                if (breaches >= 0 && b > breaches)
                    Sender.Send(Json.Obj("type", "hull_breach", "breaches", b));
                if (b >= 0) breaches = b;
            }

            // Void jump phase changes.
            if (jump)
            {
                object state = G.Get(jump, "activeState");
                string name = state?.GetType().Name;
                if (name != null && name != jumpState)
                {
                    if (jumpState != null)
                        Sender.Send(Json.Obj("type", "void_jump", "state", name));
                    jumpState = name;
                }
            }

            // Sector changes.
            object mgr = G.Static("GameSessionManager", "Instance");
            object active = G.Get(mgr, "ActiveSector");
            // Readable name lives on the sector asset; GameSessionSector.Name is
            // often a placeholder like "Missing Description".
            string sec = G.Get(G.Get(active, "SectorAsset"), "DisplayName") as string;
            if (string.IsNullOrEmpty(sec) || sec.StartsWith("Missing")) sec = G.Get(active, "Name") as string;
            if (sec != null && sec.StartsWith("Missing")) sec = null;
            if (!string.IsNullOrEmpty(sec) && sec != sector)
            {
                if (sector != null)
                    Sender.Send(Json.Obj("type", "sector_entered", "sector", sec));
                sector = sec;
            }

            // Full snapshot every 5 s, so the bot always knows the situation.
            if (Time.unscaledTime >= nextState)
            {
                nextState = Time.unscaledTime + 5f;
                bool inHub = G.Get(mgr, "InHub") is bool h && h;
                bool inSession = G.Get(mgr, "HasActiveSession") is bool s && s;
                Sender.Send(Json.Obj("type", "state",
                    "in_session", inSession, "in_hub", inHub,
                    "hull", hull ? hullFrac : -1f, "breaches", breaches,
                    "void_jump", jumpState ?? "", "sector", sector ?? "",
                    "shields", ShieldSummary()));
            }
        }

        int CountBreaches()
        {
            try
            {
                var t = Traverse.Create(hull);
                int major = t.Method("NumberOfMajorBreaches").GetValue<int>();
                int minor = t.Method("NumberOfMinorBreaches").GetValue<int>();
                return major + minor;
            }
            catch (Exception) { return -1; }
        }
    }

    /// <summary>
    /// Read-only player telemetry for the AI agent, 10 times a second: where the local
    /// player is and looks, in the player ship's own coordinates (the ship moves through
    /// space, its interior doesn't), what they sit in and what's under the crosshair.
    /// Every 3 s also the ship's posts: every chair (helm, turrets...) with the spot to
    /// stand at to sit down.
    /// </summary>
    internal class Telemetry : MonoBehaviour
    {
        /// <summary>
        /// Send rate, set by the agent in its reply: high only while it records or
        /// walks, low otherwise, so the game doesn't pay for data nobody uses.
        /// </summary>
        internal static volatile float Hz = 2f;
        /// <summary>Agent has no station list (e.g. it restarted): send it on the next tick.</summary>
        internal static volatile bool StationsWanted;

        /// <summary>Agent's reply to a telemetry POST: {"hz": 10, "need_stations": true}. Sender thread.</summary>
        internal static void OnAgentReply(string body)
        {
            if (string.IsNullOrEmpty(body)) return;
            var m = System.Text.RegularExpressions.Regex.Match(body, "\"hz\"\\s*:\\s*([0-9.]+)");
            if (m.Success && float.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out float hz))
                Hz = hz;
            if (body.Contains("\"need_stations\": true") || body.Contains("\"need_stations\":true"))
                StationsWanted = true;
        }

        Type chairType;
        System.Reflection.MethodInfo isOnPlayerShip;
        float nextSend, nextStations, nextIdle;
        Transform stationsFrame;

        void Start()
        {
            chairType = G.TypeByName("ChairBase");
            var lpType = G.TypeByName("CG.Game.Player.LocalPlayer");
            if (lpType != null) isOnPlayerShip = AccessTools.Method(lpType, "IsOnPlayerShip");
        }

        void Update()
        {
            if (Time.unscaledTime < nextSend || string.IsNullOrEmpty(Plugin.AgentUrl.Value)) return;
            nextSend = Time.unscaledTime + 1f / Mathf.Clamp(Hz, 0.5f, 20f);
            try { Tick(); }
            catch (Exception e) { Plugin.Log.LogDebug("telemetry: " + e.Message); }
        }

        /// <summary>The player ship's moving platform: the frame all positions are given in.</summary>
        static Transform ShipFrame(out string shipName)
        {
            shipName = "";
            var ship = G.Get(G.Static("CG.Game.ClientGame", "Current"), "PlayerShip") as Component;
            if (!ship) return null;
            shipName = G.Name(ship);
            var plat = G.Get(ship, "Platform") as Component;
            return plat ? plat.transform : ship.transform;
        }

        void Tick()
        {
            var lp = G.Static("CG.Game.Player.LocalPlayer", "Instance") as Component;
            Transform frame = ShipFrame(out string shipName);
            if (!lp || !frame)
            {
                if (Time.unscaledTime >= nextIdle)
                {
                    nextIdle = Time.unscaledTime + 1f;
                    Sender.SendAgent(Json.Obj("type", "player", "active", false));
                }
                return;
            }

            // View direction from the camera; position from the character's feet.
            var camCtl = G.Get(lp, "CamControl");
            var cam = G.Get(camCtl, "Transform") as Transform;
            if (!cam && camCtl is Component cc && cc) cam = cc.transform;
            Vector3 pos = frame.InverseTransformPoint(lp.transform.position);
            Quaternion rot = Quaternion.Inverse(frame.rotation) * (cam ? cam.rotation : lp.transform.rotation);
            Vector3 e = rot.eulerAngles;
            float pitch = e.x > 180f ? e.x - 360f : e.x;

            // Seated: the SittingInChair ability is active -> its chair's module.
            string seated = "";
            object loco = G.Get(lp, "Locomotion");
            if (G.Get(loco, "Abilities") is System.Collections.IEnumerable abilities)
                foreach (var ab in abilities)
                    if (ab != null && ab.GetType().Name == "SittingInChair" && G.Get(ab, "IsActive") is bool on && on)
                        seated = G.Name(G.Get(G.Get(ab, "Chair"), "ConnectedModule"));

            // What the crosshair is on (the thing E/F would use).
            var hover = G.Get(G.Get(lp, "raycastHandler"), "Current") as Component;
            string hoverName = hover ? G.Name(hover) : "";
            string hoverType = hover ? hover.GetType().Name : "";
            string hoverOwner = hover ? G.Name(hover.transform.parent) : "";

            bool onShip = false;
            try { onShip = isOnPlayerShip != null && (bool)isOnPlayerShip.Invoke(lp, null); } catch (Exception) { }

            Sender.SendAgent(Json.Obj("type", "player", "active", true,
                "t", Time.realtimeSinceStartup,
                "ship", shipName, "on_ship", onShip,
                "in_space", G.Get(lp, "IsInSpace") is bool sp && sp,
                "pos", RawJson.Vec(pos), "yaw", e.y, "pitch", pitch,
                "seated", seated,
                "hover", hoverName, "hover_type", hoverType, "hover_parent", hoverOwner));

            // Chairs: a whole-scene search, so only when the ship changes, plus a slow
            // refresh (every 30 s) in case modules got built or the agent restarted.
            if (frame != stationsFrame || Time.unscaledTime >= nextStations || StationsWanted)
            {
                stationsFrame = frame;
                StationsWanted = false;
                nextStations = Time.unscaledTime + 30f;
                SendStations(frame, shipName);
            }
        }

        void SendStations(Transform frame, string shipName)
        {
            if (chairType == null) return;
            var items = new List<string>();
            foreach (var o in FindObjectsOfType(chairType))
            {
                if (!(o is Component c) || !c || c.transform.root != frame.root) continue;
                var module = G.Get(o, "ConnectedModule") as Component;
                var stand = G.Get(o, "UnseatedPoint") as Transform;
                var clicker = G.Get(o, "Clicker") as Component;
                items.Add(Json.Obj(
                    "chair", G.Name(c), "chair_type", o.GetType().Name,
                    "module", module ? G.Name(module) : "", "module_type", module ? module.GetType().Name : "",
                    "pos", RawJson.Vec(frame.InverseTransformPoint(c.transform.position)),
                    "stand", stand ? RawJson.Vec(frame.InverseTransformPoint(stand.position)) : null,
                    "clicker", clicker ? RawJson.Vec(frame.InverseTransformPoint(clicker.transform.position)) : null));
            }
            Sender.SendAgent(Json.Obj("type", "stations", "ship", shipName, "stations", RawJson.Array(items)));
        }
    }
}
