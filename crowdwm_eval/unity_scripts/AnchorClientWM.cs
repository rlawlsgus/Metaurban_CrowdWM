using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using UnityEngine.Networking;
using Newtonsoft.Json;

using UnityEngine.UI;
using TMPro;

public class AnchorClientWM : MonoBehaviour
{
    public TextMeshProUGUI text;

    [Header("Control Settings")]
    public bool manualControl = false;
    public int agentIndex = 0;
    public bool verbose = false;

    [Header("Server Settings")]
    [SerializeField] private string serverUrl = "http://163.152.162.171:8000/predict";
    public int requestTimeoutSec = 5;

    [Header("Goal & Stop Settings")]
    public Transform Goal;
    public float goalReachThreshold = 1.0f;
    public bool stopOnGoal = true;
    public bool deactivateOnGoal = true;

    [Header("Group Settings")]
    public List<Transform> groupMembers = new List<Transform>();

    [Header("Coordinate Settings")]
    public bool flipX = false;
    public bool flipZ = false;

    [Header("Prediction Interpret Settings")]
    public float predScale = 1f;
    public float predEps = 1e-6f;
    public bool offsetsAreCumulative = true;
    public bool predIsInAgentLocalFrame = false;
    public float yawOffsetDeg = 0f;

    [Header("Playback Timing")]
    [Min(1f)] public float fps = 25f;
    public bool useFpsAsServerStepTime = true;
    public float batchPlaybackSeconds = 0.8f;
    public float minStepDt = 0.001f;

    [Header("Remaining Time Settings")]
    public bool useMyRemainingTime = false;
    public float remainingTimeOverride = 50f;
    [SerializeField] private float _currentRemainingTime;

    [Header("Camera Settings")]
    public Camera agentCamera;
    public int imageWidth = 224;
    public int imageHeight = 224;

    [Header("Prefetch Settings")]
    public bool enablePrefetch = true;
    public float prefetchSafetyMarginSec = 0.15f;
    public int minLeadSteps = 2;
    public int maxBufferedTrajs = 3;

    [Header("Stitch/Smoothing Settings")]
    public int stitchSmoothSteps = 3;
    [Range(0.0f, 1.0f)] public float stitchLerpAlpha = 0.7f;
    public bool startFromNearestWaypoint = true;

    [Header("OverMind Settings")]
    public bool useOverMind = false;

    [Header("OverMind Output Selection")]
    [Tooltip("���� output�� float[][][]�� �� �� ��° head�� traj�� ����")]
    public int overMindHeadIndex = 0;

    [Header("Rotation Settings")]
    public float rotateMinDist = 0.05f;

    [Header("Evaluation Settings")]
    [Tooltip("20프레임마다 GT 위치로 강제 교정하여 오차 누적을 방지합니다. (ADE/FDE 측정용)")]
    public bool enableGTCorrection = false;

    [Header("WM Settings")]
    public string agentTag = "Agent";
    public string dynamicObjectTag = "Vehicle";
    public int maxNearbyAgents = 5;
    public int maxNearbyDynamicObjects = 3;
    public float nearbyAgentRadius = 7.0f;
    public float nearbyDynamicRadius = 15.0f;
    public bool zeroPadWMInputs = true;
    public bool logMergedPayloadJson = false;

    [Header("Velocity Tracking Settings")]
    [Tooltip("�� �Ÿ� ���� �������� ������ ����")]
    public float motionPositionEpsilon = 0.0005f;

    [Tooltip("�� �ð� �̻� ���� �̵��� ������ current velocity�� 0���� ����")]
    public float stationaryResetSec = 0.12f;

    [Header("Velocity Debug / Bootstrap Settings")]
    [Tooltip("ù ��û ���� Rigidbody.velocity�� self velocity �ʱⰪ���� ���")]
    public bool seedSelfVelocityFromRigidbody = true;

    [Tooltip("Start ���� ù ��û ���� FixedUpdate�� �� �� ��ٷ� Rigidbody.velocity�� �ݿ��� ��ȸ�� ��")]
    public bool waitForFixedUpdateBeforeFirstRequest = true;

    [Tooltip("velocity ���� ����� �α� ���")]
    public bool logVelocityDebug = true;

    [Tooltip("payload ���� ���� current/previous velocity�� ���ø� ���¸� �� �α׷� ���")]
    public bool logVelocityPayloadDetail = true;

    [Tooltip("�� ������ ���� velocity�� bootstrap ������� ���� ����")]
    public float bootstrapVelocityEpsilon = 0.0005f;

    [Header("Past Path LineRenderer")]
    public bool drawPastPath = true;

    [Tooltip("LineRenderer�� ����� Material. ��������� Sprites/Default�� �ڵ� �����մϴ�.")]
    public Material pastPathMaterial;

    [Tooltip("���� �β�")]
    public float pastPathWidth = 0.05f;

    [Tooltip("���� ��")]
    public Color pastPathColor = new Color(1f, 0.2f, 1f, 1f);

    [Tooltip("������ ��� ������ y ������")]
    public float pastPathYOffset = 0.02f;

    [Tooltip("�� �� ���� �ּ� �Ÿ�(�� �̻� �������� ���� �� �߰�)")]
    public float pastPathMinPointDistance = 0.05f;

    [Tooltip("�ִ� ���� �� ����(�ʰ��ϸ� ���ʺ��� ����)")]
    public int pastPathMaxPoints = 2000;

    [Tooltip("LineRenderer ������Ʈ�� �� ���̾�� ����")]
    public string pathLayerName = "UI";

    [Tooltip("LineRenderer sorting layer name (�ʿ� ��)")]
    public string pathSortingLayerName = "UI";

    [Tooltip("LineRenderer sorting order (�ʿ� ��)")]
    public int pathSortingOrder = 100;

    private LineRenderer _pastPathLR;
    private readonly List<Vector3> _pastPathPoints = new List<Vector3>(2048);
    private Vector3 _lastPastPathRecordedPos;
    private bool _hasPastPathInit = false;

    [Header("Group Gizmos")]
    public bool drawGroupGizmos = true;

    [Tooltip("false: �� -> others / true: all pairs (����鳢���� ����)")]
    public bool groupLinesAllPairs = false;

    public float groupLineYOffset = 0.1f;
    public Color groupLineColor = Color.yellow;

    public bool drawGroupMemberSpheres = true;
    public float groupMemberSphereRadius = 0.15f;
    public Color groupMemberSphereColor = new Color(1f, 0.6f, 0f, 1f);

    private class TrajBatch
    {
        public float[][] traj;
        public Vector3 requestBasePos;
        public Quaternion requestBaseRot;
        public float stepDt;
        public float rttSec;
        public float serverLatencySec;
        public int? anchorIdx;
        public int startIndexHint;
    }

    [Serializable]
    private class ServerResponseData
    {
        public float[][] output;
        public float latency_sec;
        public int? anchor_idx;
    }

    [Serializable]
    private class WMDebugPayload
    {
        public int agent_idx;
        public float[] current_velocity;
        public float[] previous_velocity;
        public float[] relative_goal_position;
        public List<float[]> nearby_agents;
        public List<float[]> nearby_dynamic_objects;
    }

    private sealed class MotionState
    {
        public bool initialized;
        public Vector3 lastPos;
        public float lastTime;

        public Vector3 currentVelocity;
        public Vector3 previousVelocity;

        public float lastVelocityUpdateTime;

        public Vector3 lastDelta;
        public float lastSampleDt;
        public string lastVelocitySource;
    }

    private RenderTexture _renderTexture;
    private Texture2D _texture2D;
    private Vector3 _globalGoalPosition;
    private Vector3 _predictedWorldTarget;

    private bool _isGoalReached = false;
    public bool IsGoalReached => _isGoalReached;
    public bool IsPlaying => _currentlyPlaying != null || _trajQueue.Count > 0;

    // Strict Lock-Step을 위한 실시간 대기 상태 체크
    public bool IsWaitingForResponse => useOverMind && !_isGoalReached && _trajQueue.Count == 0 && _currentlyPlaying == null;

    private int GetMyNumericId()
    {
        string n = name.Replace("_Sim", "");
        if (n.StartsWith("ped_") && int.TryParse(n.Substring(4), out int id)) return id;
        return agentIndex;
    }

    private readonly Queue<TrajBatch> _trajQueue = new Queue<TrajBatch>();
    private readonly Dictionary<Transform, MotionState> _motionStates = new Dictionary<Transform, MotionState>(256);
    private bool _requestInFlight = false;
    private float _avgRttSec = 0.8f;
    private float _lastStepDt = 0.04f;
    private TrajBatch _currentlyPlaying = null;
    private int _currentIndex = 0;
    private bool _started = false;
    private int _velocityDebugSeq = 0;

    private bool _goalNotified = false;

    [Header("Animation Settings")]
    public Animator animator;
    public string blendParam = "Blend";

    public float speedAtBlend1 = 0.6f;
    public float speedAtBlend2 = 1.8f;

    public float blendDampTime = 0.12f;

    private int _blendHash;

    private Rigidbody rb;

    void Awake()
    {
        rb = this.GetComponent<Rigidbody>();

        for (int i = 0; i <= 8; i++)
        {
            if (i < transform.childCount) transform.GetChild(i).gameObject.SetActive(false);
        }

        int maxIndex = Mathf.Min(7, transform.childCount - 1);
        if (maxIndex >= 0)
        {
            int pick = UnityEngine.Random.Range(0, maxIndex + 1);
            transform.GetChild(pick).gameObject.SetActive(true);
        }

        if (animator == null) animator = GetComponentInChildren<Animator>();
        _blendHash = Animator.StringToHash(blendParam);

        InitializeCamera();
        SetupPastPathLineRenderer();
    }

    void Start()
    {
        _started = true;
        InitAndRun();
    }

    float ingtime = 0.0f;

    void LateUpdate()
    {
        UpdateMotionState(transform);
        RefreshNearbyMotionStates();
    }

    void FixedUpdate()
    {
        if (rb != null && !rb.isKinematic)
        {
            rb.angularVelocity = Vector3.zero;
        }

        if (text != null)
        {
            ingtime += Time.deltaTime;
            text.text = ingtime.ToString();
        }
    }

    private bool HasParameter(string paramName, Animator anim)
    {
        if (anim == null) return false;
        foreach (AnimatorControllerParameter param in anim.parameters)
        {
            if (param.name == paramName) return true;
        }
        return false;
    }

    private void SafeSetBool(string paramName, bool value)
    {
        if (animator != null && HasParameter(paramName, animator))
        {
            animator.SetBool(paramName, value);
        }
    }

    void OnEnable()
    {
        if (_started) InitAndRun();
    }

    void OnDestroy()
    {
        if (_renderTexture != null) _renderTexture.Release();
        if (_texture2D != null) Destroy(_texture2D);

        NotifyGoalReachedToOverMindIfNeeded();

        if (_pastPathLR != null)
        {
            Destroy(_pastPathLR.gameObject);
            _pastPathLR = null;
        }
    }

    void InitAndRun()
    {
        _isGoalReached = false;
        _goalNotified = false;

        _trajQueue.Clear();
        _requestInFlight = false;
        _currentlyPlaying = null;
        _currentIndex = 0;

        _motionStates.Clear();

        InitializeRemainingTime();
        SetNewGlobalGoal();

        ResetPastPath();

        if (manualControl) StartCoroutine(CoPlaybackLoop());
        else StartCoroutine(CoBootstrapAndRun());
    }

    IEnumerator CoBootstrapAndRun()
    {
        yield return null;

        // Time.timeScale=0 인 상태에서 WaitForFixedUpdate를 하면 데드락이 발생하므로
        // 시간이 정지된 상태라면 바로 진행하도록 수정합니다.
        if (waitForFixedUpdateBeforeFirstRequest && Time.timeScale > 0)
            yield return new WaitForFixedUpdate();

        SetNewGlobalGoal();

        PrimeSelfMotionState();
        UpdateMotionState(transform);

        if (logVelocityDebug)
        {
            Vector3 cv = GetTrackedVelocity(transform);
            Vector3 pv = GetTrackedPreviousVelocity(transform);
            Debug.Log($"[AnchorClientWM][Bootstrap] self current=({cv.x:F4}, {cv.z:F4}) previous=({pv.x:F4}, {pv.z:F4}) source={GetVelocitySource(transform)}");
        }

        yield return StartCoroutine(CoRequestAndEnqueueBatch());
        StartCoroutine(CoPlaybackLoop());
        if (enablePrefetch) StartCoroutine(CoPrefetchLoop());
    }

    IEnumerator CoPlaybackLoop()
    {
        while (!_isGoalReached)
        {
            if (Goal != null) _globalGoalPosition = Goal.position;
            if (stopOnGoal && Vector3.Distance(transform.position, _globalGoalPosition) < goalReachThreshold) { MarkGoalReached(); yield break; }

            if (_trajQueue.Count == 0)
            {
                // 데이터가 없고 요청 중이 아니라면 새로운 앵커 요청
                if (!_requestInFlight)
                {
                    yield return StartCoroutine(CoRequestAndEnqueueBatch());
                }

                // 요청 후에도 데이터가 아직 없다면(통신 중) 한 프레임 대기
                if (_trajQueue.Count == 0)
                {
                    yield return null;
                    continue;
                }
            }

            _currentlyPlaying = _trajQueue.Dequeue();
            if (_currentlyPlaying == null || _currentlyPlaying.traj == null || _currentlyPlaying.traj.Length == 0)
            {
                _currentlyPlaying = null;
                yield return null;
                continue;
            }

            yield return StartCoroutine(CoPlayBatch(_currentlyPlaying));
            _currentlyPlaying = null;

            // 20프레임 재생 완료 후 GT 위치로 강제 텔레포트 (오차 누적 방지, 옵션 활성화 시에만)
            if (enableGTCorrection && ADEManager.Instance != null)
            {
                int currentFrame = ADEManager.Instance.GetCurrentSimulationFrame();
                int myId = GetMyNumericId();
                Vector3 gtPos = ADEManager.Instance.GetGTWorldPosition(myId, currentFrame);

                if (gtPos != Vector3.zero)
                {
                    transform.position = gtPos;
                    // 물리 상태 초기화 (텔레포트 후 관성에 의한 흔들림 방지)
                    if (rb != null && !rb.isKinematic) { rb.velocity = Vector3.zero; rb.angularVelocity = Vector3.zero; }
                }
            }
        }

        if (logVelocityDebug) Debug.Log($"[AnchorClientWM] PlaybackLoop queue={_trajQueue.Count}, currentPlaying={_currentlyPlaying != null}");
    }

    IEnumerator CoPrefetchLoop()
    {
        while (!_isGoalReached)
        {
            if (_requestInFlight)
            {
                yield return null;
                continue;
            }

            if (_trajQueue.Count >= Mathf.Max(1, maxBufferedTrajs))
            {
                yield return null;
                continue;
            }

            if (_currentlyPlaying == null)
            {
                yield return StartCoroutine(CoRequestAndEnqueueBatch());
                yield return null;
                continue;
            }

            float stepDt = Mathf.Max(minStepDt, _currentlyPlaying.stepDt);
            int leadSteps = Mathf.CeilToInt((_avgRttSec + prefetchSafetyMarginSec) / stepDt);
            leadSteps = Mathf.Max(minLeadSteps, leadSteps);

            int remainingSteps = GetRemainingSteps(_currentlyPlaying, _currentIndex);
            if (remainingSteps <= leadSteps)
                yield return StartCoroutine(CoRequestAndEnqueueBatch());

            yield return null;
        }
    }

    int GetRemainingSteps(TrajBatch batch, int currentIndex)
    {
        if (batch == null || batch.traj == null) return 0;
        int start = Mathf.Clamp(batch.startIndexHint, 0, batch.traj.Length);
        int idx = Mathf.Clamp(currentIndex, start, batch.traj.Length);
        return Mathf.Max(0, batch.traj.Length - idx);
    }

    public void RequestDecision(Action onComplete)
    {
        if (_requestInFlight)
        {
            onComplete?.Invoke();
            return;
        }

        StartCoroutine(CoRequestAndEnqueueBatch(onComplete));
    }

    IEnumerator CoRequestAndEnqueueBatch(Action onComplete = null)
    {
        if (_isGoalReached)
        {
            onComplete?.Invoke();
            yield break;
        }

        _requestInFlight = true;

        Vector3 requestBasePos = transform.position;
        Quaternion requestBaseRot = transform.rotation;

        byte[] imageBytes = CaptureView();
        if (imageBytes == null || imageBytes.Length == 0)
        {
            _requestInFlight = false;
            onComplete?.Invoke();
            yield break;
        }

        float[] goalPos = GetRelativeGoalPositionArray();
        float remTime = Mathf.Max(0f, _currentRemainingTime);
        List<float[]> groupRels = GetGroupRelativePositions();

        UpdateMotionState(transform);

        Vector3 myCurrentVelWorld = GetTrackedVelocity(transform);
        Vector3 myPreviousVelWorld = GetTrackedPreviousVelocity(transform);

        float[] currentVelocity = ToPlanarArray(myCurrentVelWorld);
        float[] previousVelocity = ToPlanarArray(myPreviousVelWorld);

        LogVelocityPayloadDebug("before_request", transform, myCurrentVelWorld, myPreviousVelWorld);

        List<float[]> nearbyAgentRows = GetNearbyAgentRows(myCurrentVelWorld);
        List<float[]> nearbyDynamicRows = GetNearbyDynamicRows(myCurrentVelWorld);

        if (logMergedPayloadJson)
        {
            var dbg = new WMDebugPayload
            {
                agent_idx = agentIndex,
                current_velocity = currentVelocity,
                previous_velocity = previousVelocity,
                relative_goal_position = goalPos,
                nearby_agents = nearbyAgentRows,
                nearby_dynamic_objects = nearbyDynamicRows
            };

            Debug.Log("[AnchorClientWM] merged payload = " + JsonConvert.SerializeObject(dbg));
        }

        float t0 = Time.realtimeSinceStartup;
        float rtt = 0f;

        float[][] output2d = null;
        float latency = 0f;
        int? anchorIdx = null;

        if (useOverMind)
        {
            bool done = false;

            if (OverMindManagerWM.Instance == null)
            {
                Debug.LogError("[AnchorClientWM] useOverMind=true but OverMindManagerWM.Instance is null.");
                done = true;
            }
            else
            {
                OverMindManagerWM.Instance.RegisterRequest(
                    agentIndex,
                    imageBytes,
                    goalPos,
                    remTime,
                    groupRels,
                    currentVelocity,
                    previousVelocity,
                    nearbyAgentRows,
                    nearbyDynamicRows,
                    (output, serverLatency, receivedAnchorIdx) =>
                    {
                        output2d = output;
                        latency = serverLatency;
                        anchorIdx = receivedAnchorIdx;
                        done = true;
                    },
                    () =>
                    {
                        done = true;
                    }
                );
            }

            if (OverMindManagerWM.Instance != null && OverMindManagerWM.Instance.videoRecordingMode)
            {
                while (!done && !_isGoalReached) { /* Busy wait */ }
            }
            else
            {
                yield return new WaitUntil(() => done || _isGoalReached);
            }
            rtt = Mathf.Max(0f, Time.realtimeSinceStartup - t0);
        }
        else
        {
            string jsonResponse = null;

            yield return StartCoroutine(
                CoSendRequest(
                    imageBytes,
                    goalPos,
                    remTime,
                    groupRels,
                    currentVelocity,
                    previousVelocity,
                    nearbyAgentRows,
                    nearbyDynamicRows,
                    (res) => { jsonResponse = res; }
                )
            );

            rtt = Mathf.Max(0f, Time.realtimeSinceStartup - t0);

            if (!string.IsNullOrEmpty(jsonResponse))
            {
                try
                {
                    var data = JsonConvert.DeserializeObject<ServerResponseData>(jsonResponse);
                    if (data != null && data.output != null && data.output.Length > 0)
                    {
                        output2d = data.output;
                        latency = data.latency_sec;
                        anchorIdx = data.anchor_idx;
                    }
                }
                catch (Exception e)
                {
                    Debug.LogError($"JSON Error: {e.Message}");
                }
            }
        }

        if (!_isGoalReached && output2d != null)
        {
            ApplyOutput(output2d, requestBasePos, requestBaseRot, rtt, latency, anchorIdx);
        }

        _requestInFlight = false;
        onComplete?.Invoke();

        if (verbose)
        {
            Debug.Log($"[AnchorClientWM] output2d null? {output2d == null}, len={(output2d == null ? -1 : output2d.Length)}");
            if (output2d != null)
            {
                for (int i = 0; i < output2d.Length; i++)
                    Debug.Log($"[AnchorClientWM] Agent{agentIndex} output[{i}] = [{string.Join(", ", output2d[i])}]");
            }
        }
    }

    public void ApplyOutput(float[][][] output3d)
    {
        ApplyOutput(output3d, transform.position, transform.rotation, 0f, 0f, null);
    }

    public void ApplyOutput(float[][][] output3d, Vector3 requestBasePos, Quaternion requestBaseRot, float rttSec, float serverLatencySec, int? anchorIdx)
    {
        if (output3d == null || output3d.Length == 0) return;
        if (_isGoalReached) return;

        int head = Mathf.Clamp(overMindHeadIndex, 0, output3d.Length - 1);
        float[][] traj = output3d[head];
        if (traj == null || traj.Length == 0) return;

        EnqueueTrajectory(traj, requestBasePos, requestBaseRot, rttSec, serverLatencySec, anchorIdx);
    }

    public void ApplyOutput(float[][] output2d)
    {
        ApplyOutput(output2d, transform.position, transform.rotation, 0f, 0f, null);
    }

    public void ApplyOutput(float[][] output2d, Vector3 requestBasePos, Quaternion requestBaseRot, float rttSec, float serverLatencySec, int? anchorIdx)
    {
        if (output2d == null || output2d.Length == 0) return;
        if (_isGoalReached) return;

        EnqueueTrajectory(output2d, requestBasePos, requestBaseRot, rttSec, serverLatencySec, anchorIdx);
    }

    private void EnqueueTrajectory(float[][] traj, Vector3 requestBasePos, Quaternion requestBaseRot, float rttSec, float serverLatencySec, int? anchorIdx)
    {
        int startIndex = 0;
        if (traj.Length > 0 && traj[0] != null && traj[0].Length >= 2)
        {
            float x0 = flipX ? -traj[0][0] : traj[0][0];
            float z0 = flipZ ? -traj[0][1] : traj[0][1];
            if (x0 * x0 + z0 * z0 <= predEps) startIndex = 1;
        }

        int stepsToPlay = Mathf.Max(0, traj.Length - startIndex);
        float stepDt = useFpsAsServerStepTime
            ? 1f / Mathf.Max(1f, fps)
            : batchPlaybackSeconds / Mathf.Max(1, stepsToPlay);

        stepDt = Mathf.Max(minStepDt, stepDt);

        _avgRttSec = 0.9f * _avgRttSec + 0.1f * Mathf.Max(0f, rttSec);

        TrajBatch batch = new TrajBatch
        {
            traj = traj,
            requestBasePos = requestBasePos,
            requestBaseRot = requestBaseRot,
            stepDt = stepDt,
            rttSec = rttSec,
            serverLatencySec = serverLatencySec,
            anchorIdx = anchorIdx,
            startIndexHint = startIndex
        };

        if (_trajQueue.Count >= Mathf.Max(1, maxBufferedTrajs))
            _trajQueue.Dequeue();

        _trajQueue.Enqueue(batch);

        if (verbose)
        {
            Debug.Log($"[AnchorClientWM] EnqueueTrajectory trajLen={traj.Length}, startIndex={startIndex}");
            Debug.Log($"[AnchorClientWM] queue count after enqueue = {_trajQueue.Count}");
        }
    }

    IEnumerator CoPlayBatch(TrajBatch batch)
    {
        Vector3 basePos = transform.position;
        Quaternion baseRot = transform.rotation;
        Vector3 runningPos = basePos;
        _replanAttempts = 0;

        int startIndex = Mathf.Clamp(batch.startIndexHint, 0, batch.traj.Length);

        if (startFromNearestWaypoint)
            startIndex = Mathf.Clamp(
                FindNearestWaypointIndex(batch, basePos, baseRot, transform.position, startIndex),
                startIndex,
                batch.traj.Length - 1
            );

        _currentIndex = startIndex;
        _lastStepDt = batch.stepDt;

        if (!offsetsAreCumulative && startIndex > 0)
        {
            for (int k = 0; k < startIndex; k++)
            {
                var pk = batch.traj[k];
                if (pk == null || pk.Length < 2) continue;

                Vector3 offk = new Vector3(
                    flipX ? -pk[0] : pk[0],
                    0f,
                    flipZ ? -pk[1] : pk[1]
                ) * predScale;

                if (predIsInAgentLocalFrame) offk = baseRot * offk;
                runningPos += offk;
            }
        }

        int smoothLeft = Mathf.Max(0, stitchSmoothSteps);

        for (int i = startIndex; i < batch.traj.Length; i++)
        {
            _currentIndex = i;

            if (_isGoalReached) yield break;

            if (Goal != null) _globalGoalPosition = Goal.position;

            if (stopOnGoal && Vector3.Distance(transform.position, _globalGoalPosition) < goalReachThreshold)
            {
                MarkGoalReached();
                yield break;
            }

            var p = batch.traj[i];
            if (p == null || p.Length < 2)
            {
                yield return new WaitForSeconds(batch.stepDt);
                continue;
            }

            Vector3 offset = new Vector3(
                flipX ? -p[0] : p[0],
                0f,
                flipZ ? -p[1] : p[1]
            ) * predScale;

            if (predIsInAgentLocalFrame) offset = baseRot * offset;

            Vector3 target = offsetsAreCumulative ? basePos + offset : (runningPos += offset);
            target.y = transform.position.y;

            TryAdjustYToStair(ref target);

            _predictedWorldTarget = target;

            if (enableCollisionReplan && !_isGoalReached)
            {
                if (Time.time - _lastReplanTime > replanCooldownSec)
                {
                    CollisionType ct;
                    RaycastHit hit;

                    if (PredictCollision(transform.position, target, out ct, out hit) && ShouldReplanFor(ct))
                    {
                        _lastReplanTime = Time.time;

                        if (debugLogCollision)
                        {
                            string hitName = (hit.collider != null) ? hit.collider.name : "null";
                            Debug.Log($"[Replan] collision predicted: {ct} with {hitName}, dist={hit.distance:F3}");
                        }

                        if (_replanAttempts < maxReplanAttemptsPerBatch)
                        {
                            _replanAttempts++;

                            _trajQueue.Clear();
                            _currentlyPlaying = null;

                            if (_requestInFlight)
                            {
                                yield return new WaitUntil(() => _trajQueue.Count > 0 || _isGoalReached);
                            }
                            else
                            {
                                bool done = false;
                                RequestDecision(() => done = true);
                                yield return new WaitUntil(() => done || _isGoalReached);

                                if (_trajQueue.Count == 0 && !_isGoalReached)
                                    yield return null;
                            }

                            yield break;
                        }
                        else
                        {
                            SetBlendFromSpeed(0f);
                            yield return new WaitForSeconds(holdSecondsWhenReplanFails);
                            _replanAttempts = 0;
                            yield return null;
                            continue;
                        }
                    }
                }
            }

            Vector3 dir = target - transform.position;
            dir.y = 0f;

            float minDistSq = rotateMinDist * rotateMinDist;

            if (dir.sqrMagnitude >= minDistSq)
            {
                Quaternion look = Quaternion.LookRotation(dir.normalized, Vector3.up) * Quaternion.Euler(0f, yawOffsetDeg, 0f);
                transform.rotation = (smoothLeft > 0)
                    ? Quaternion.Slerp(transform.rotation, look, stitchLerpAlpha)
                    : look;
            }

            float intendedSpeed = (batch.stepDt > 0f) ? (dir.magnitude / batch.stepDt) : 0f;
            SetBlendFromSpeed(intendedSpeed);

            Vector3 prevWorldPos = transform.position;

            if (smoothLeft > 0)
            {
                transform.position = Vector3.Lerp(transform.position, target, stitchLerpAlpha);
                smoothLeft--;
            }
            else
            {
                transform.position = target;
            }

            RegisterSelfMovementStep(prevWorldPos, transform.position, batch.stepDt);

            if (logVelocityDebug)
            {
                Vector3 cv = GetTrackedVelocity(transform);
                Vector3 pv = GetTrackedPreviousVelocity(transform);
                LogVelocityPayloadDebug("after_step", transform, cv, pv);
            }

            RecordPastPathPoint(transform.position);

            if (_currentRemainingTime > 1f)
                _currentRemainingTime = Mathf.Max(0f, _currentRemainingTime - batch.stepDt);
            else
                _currentRemainingTime += (Vector3.Distance(transform.position, _globalGoalPosition) < 5.0f) ? 1.0f : 1.0f;

            yield return new WaitForSeconds(batch.stepDt);
        }
    }

    private void MarkGoalReached()
    {
        if (_isGoalReached) return;

        _isGoalReached = true;

        NotifyGoalReachedToOverMindIfNeeded();

        if (deactivateOnGoal) gameObject.SetActive(false);
    }

    private void NotifyGoalReachedToOverMindIfNeeded()
    {
        if (_goalNotified) return;
        _goalNotified = true;

        if (useOverMind && OverMindManagerWM.Instance != null)
        {
            OverMindManagerWM.Instance.UnregisterAgent(agentIndex);
        }
    }

    int FindNearestWaypointIndex(TrajBatch batch, Vector3 basePos, Quaternion baseRot, Vector3 currentPos, int startIndex)
    {
        int bestIdx = startIndex;
        float bestDist = float.PositiveInfinity;
        Vector3 runningPos = basePos;

        for (int i = startIndex; i < batch.traj.Length; i++)
        {
            var p = batch.traj[i];
            if (p == null || p.Length < 2) continue;

            Vector3 offset = new Vector3(
                flipX ? -p[0] : p[0],
                0f,
                flipZ ? -p[1] : p[1]
            ) * predScale;

            if (predIsInAgentLocalFrame) offset = baseRot * offset;

            Vector3 wp = offsetsAreCumulative ? basePos + offset : (runningPos += offset);
            wp.y = currentPos.y;

            float d = (wp - currentPos).sqrMagnitude;
            if (d < bestDist)
            {
                bestDist = d;
                bestIdx = i;
            }
        }

        return bestIdx;
    }

    float[] GetRelativeGoalPositionArray()
    {
        Vector3 offset = _globalGoalPosition - transform.position;
        return new float[] { flipX ? -offset.x : offset.x, flipZ ? -offset.z : offset.z };
    }

    List<float[]> GetGroupRelativePositions()
    {
        List<float[]> rels = new List<float[]>();

        foreach (var m in groupMembers)
        {
            if (m == null) continue;
            if (m == transform) continue;

            Vector3 diff = m.position - transform.position;
            rels.Add(new float[] { flipX ? -diff.x : diff.x, flipZ ? -diff.z : diff.z });
        }

        return rels;
    }

    void InitializeRemainingTime()
    {
        if (!useMyRemainingTime)
        {
            _currentRemainingTime = Vector3.Distance(this.transform.position, Goal.position);
            _currentRemainingTime *= 0.9f;
        }
        else
        {
            _currentRemainingTime = remainingTimeOverride;
        }
    }

    private void OnTriggerEnter(Collider other)
    {
        if (other.tag == "Agent")
            SafeSetBool("Collide", true);
    }

    private void OnTriggerExit(Collider other)
    {
        if (other.tag == "Agent")
            SafeSetBool("Collide", false);
    }

    void SetNewGlobalGoal()
    {
        _globalGoalPosition = (Goal != null) ? Goal.position : transform.position;
    }

    IEnumerator CoSendRequest(
        byte[] image,
        float[] goal,
        float time,
        List<float[]> groupRels,
        float[] currentVelocity,
        float[] previousVelocity,
        List<float[]> nearbyAgentRows,
        List<float[]> nearbyDynamicRows,
        Action<string> onComplete)
    {
        WWWForm form = new WWWForm();

        form.AddField("goal_position", JsonConvert.SerializeObject(new List<float[]> { goal }));
        form.AddField("remaining_time", $"[{time.ToString("F2", CultureInfo.InvariantCulture)}]");
        form.AddField("group_rel_positions", JsonConvert.SerializeObject(new List<List<float[]>> { groupRels }));
        form.AddBinaryData("image_0", image, "capture.png", "image/png");

        form.AddField("agent_idx", agentIndex.ToString(CultureInfo.InvariantCulture));
        form.AddField("current_velocity", JsonConvert.SerializeObject(currentVelocity));
        form.AddField("previous_velocity", JsonConvert.SerializeObject(previousVelocity));
        form.AddField("relative_goal_position", JsonConvert.SerializeObject(goal));
        form.AddField("nearby_agents", JsonConvert.SerializeObject(nearbyAgentRows));
        form.AddField("nearby_dynamic_objects", JsonConvert.SerializeObject(nearbyDynamicRows));
        form.AddBinaryData("cur_img", image, "cur_img.png", "image/png");

        using (UnityWebRequest www = UnityWebRequest.Post(serverUrl, form))
        {
            www.timeout = Mathf.Max(1, requestTimeoutSec);
            yield return www.SendWebRequest();

            if (www.result == UnityWebRequest.Result.Success)
            {
                onComplete?.Invoke(www.downloadHandler.text);
            }
            else
            {
                string body = (www.downloadHandler != null) ? www.downloadHandler.text : "";
                Debug.LogWarning($"[AnchorClientWM] Request failed: {www.responseCode} / {www.error}\n{body}");
                onComplete?.Invoke(null);
            }
        }
    }

    private void SetBlendFromSpeed(float speed)
    {
        if (animator == null) return;

        float blend;
        if (speed <= 0f) blend = 0f;
        else if (speed <= speedAtBlend1)
            blend = Mathf.InverseLerp(0f, speedAtBlend1, speed);
        else
            blend = 1f + Mathf.InverseLerp(speedAtBlend1, speedAtBlend2, speed);

        blend = Mathf.Clamp(blend, 0f, 2f);
        animator.SetFloat(_blendHash, blend, blendDampTime, Time.deltaTime);
    }

    void InitializeCamera()
    {
        if (agentCamera == null) agentCamera = GetComponentInChildren<Camera>();
        _renderTexture = new RenderTexture(imageWidth, imageHeight, 24);
        _texture2D = new Texture2D(imageWidth, imageHeight, TextureFormat.RGB24, false);
    }

    byte[] CaptureView()
    {
        if (agentCamera == null || _renderTexture == null || _texture2D == null) return null;

        RenderTexture prev = RenderTexture.active;
        agentCamera.targetTexture = _renderTexture;
        agentCamera.Render();

        RenderTexture.active = _renderTexture;
        _texture2D.ReadPixels(new Rect(0, 0, imageWidth, imageHeight), 0, 0);
        _texture2D.Apply();

        agentCamera.targetTexture = null;
        RenderTexture.active = prev;

        return _texture2D.EncodeToPNG();
    }

    private void SetupPastPathLineRenderer()
    {
        if (!drawPastPath) return;
        if (_pastPathLR != null) return;

        GameObject go = new GameObject("PastPathTrail");

        int uiLayer = LayerMask.NameToLayer(pathLayerName);
        if (uiLayer < 0) uiLayer = 5;
        go.layer = uiLayer;

        _pastPathLR = go.AddComponent<LineRenderer>();
        _pastPathLR.useWorldSpace = true;
        _pastPathLR.alignment = LineAlignment.View;
        _pastPathLR.textureMode = LineTextureMode.Stretch;
        _pastPathLR.numCapVertices = 2;
        _pastPathLR.numCornerVertices = 2;
        _pastPathLR.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        _pastPathLR.receiveShadows = false;

        if (pastPathMaterial != null)
        {
            _pastPathLR.material = pastPathMaterial;
        }
        else
        {
            Shader sh = Shader.Find("Sprites/Default");
            if (sh != null)
                _pastPathLR.material = new Material(sh);
            else
                _pastPathLR.material = new Material(Shader.Find("Unlit/Color"));
        }

        _pastPathLR.startWidth = pastPathWidth;
        _pastPathLR.endWidth = pastPathWidth;
        _pastPathLR.startColor = pastPathColor;
        _pastPathLR.endColor = pastPathColor;

        _pastPathLR.sortingLayerName = pathSortingLayerName;
        _pastPathLR.sortingOrder = pathSortingOrder;

        _pastPathLR.positionCount = 0;
    }

    private void ResetPastPath()
    {
        if (!drawPastPath) return;

        SetupPastPathLineRenderer();

        _pastPathPoints.Clear();
        _hasPastPathInit = false;

        if (_pastPathLR != null)
        {
            _pastPathLR.positionCount = 0;
        }

        RecordPastPathPoint(transform.position, force: true);
    }

    private void RecordPastPathPoint(Vector3 worldPos, bool force = false)
    {
        if (!drawPastPath) return;
        if (_pastPathLR == null) SetupPastPathLineRenderer();
        if (_pastPathLR == null) return;

        Vector3 p = worldPos;
        p.y += pastPathYOffset;

        if (!_hasPastPathInit)
        {
            _hasPastPathInit = true;
            _lastPastPathRecordedPos = p;
            _pastPathPoints.Add(p);
            ApplyPastPathToLineRenderer();
            return;
        }

        float d = Vector3.Distance(p, _lastPastPathRecordedPos);
        if (!force && d < Mathf.Max(1e-6f, pastPathMinPointDistance)) return;

        _lastPastPathRecordedPos = p;
        _pastPathPoints.Add(p);

        if (_pastPathPoints.Count > Mathf.Max(2, pastPathMaxPoints))
        {
            int removeCount = _pastPathPoints.Count - pastPathMaxPoints;
            _pastPathPoints.RemoveRange(0, removeCount);
        }

        ApplyPastPathToLineRenderer();
    }

    private void ApplyPastPathToLineRenderer()
    {
        if (_pastPathLR == null) return;
        int n = _pastPathPoints.Count;
        _pastPathLR.positionCount = n;
        for (int i = 0; i < n; i++)
        {
            _pastPathLR.SetPosition(i, _pastPathPoints[i]);
        }
    }

    void OnDrawGizmos()
    {
        if (Goal != null) _globalGoalPosition = Goal.position;

        Gizmos.color = Color.cyan;
        Gizmos.DrawLine(transform.position + Vector3.up * 0.1f, _globalGoalPosition + Vector3.up * 0.1f);

        Gizmos.color = Color.red;
        Gizmos.DrawWireSphere(_globalGoalPosition, goalReachThreshold);

        if (drawGroupGizmos && groupMembers != null && groupMembers.Count > 0)
        {
            if (drawGroupMemberSpheres)
            {
                Gizmos.color = groupMemberSphereColor;
                foreach (var m in groupMembers)
                {
                    if (m == null) continue;
                    if (m == transform) continue;
                    Gizmos.DrawSphere(m.position + Vector3.up * groupLineYOffset, groupMemberSphereRadius);
                }
            }

            Gizmos.color = groupLineColor;

            if (!groupLinesAllPairs)
            {
                Vector3 a = transform.position + Vector3.up * groupLineYOffset;
                foreach (var m in groupMembers)
                {
                    if (m == null) continue;
                    if (m == transform) continue;
                    Vector3 b = m.position + Vector3.up * groupLineYOffset;
                    Gizmos.DrawLine(a, b);
                }
            }
            else
            {
                List<Transform> nodes = new List<Transform>(groupMembers.Count + 1);
                nodes.Add(transform);
                foreach (var m in groupMembers)
                {
                    if (m == null) continue;
                    if (m == transform) continue;
                    nodes.Add(m);
                }

                for (int i = 0; i < nodes.Count; i++)
                {
                    Vector3 a = nodes[i].position + Vector3.up * groupLineYOffset;
                    for (int j = i + 1; j < nodes.Count; j++)
                    {
                        Vector3 b = nodes[j].position + Vector3.up * groupLineYOffset;
                        Gizmos.DrawLine(a, b);
                    }
                }
            }
        }

        if (!Application.isPlaying) return;
    }

    [Header("Collision Replan Settings")]
    public bool enableCollisionReplan = true;

    public bool replanOnAgent = true;
    public bool replanOnObstacle = true;
    public bool replanOnBuilding = true;
    public bool replanOnVehicle = true;

    public float agentRadius = 0.25f;
    public float agentHeight = 1.7f;
    public float collisionCastSkin = 0.05f;
    public LayerMask collisionMask = ~0;

    public float replanCooldownSec = 0.15f;
    public int maxReplanAttemptsPerBatch = 3;
    public float holdSecondsWhenReplanFails = 0.4f;

    public bool debugLogCollision = false;

    private float _lastReplanTime = -999f;
    private int _replanAttempts = 0;

    [System.Flags]
    private enum CollisionType
    {
        None = 0,
        Agent = 1 << 0,
        Obstacle = 1 << 1,
        Building = 1 << 2,
        Vehicle = 1 << 3,
    }

    private bool ShouldReplanFor(CollisionType t)
    {
        if (t == CollisionType.None) return false;

        if (replanOnAgent && (t & CollisionType.Agent) != 0) return true;
        if (replanOnObstacle && (t & CollisionType.Obstacle) != 0) return true;
        if (replanOnBuilding && (t & CollisionType.Building) != 0) return true;
        if (replanOnVehicle && (t & CollisionType.Vehicle) != 0) return true;

        return false;
    }

    private CollisionType TagToCollisionType(Collider col)
    {
        if (col == null) return CollisionType.None;

        if (col.CompareTag("Agent")) return CollisionType.Agent;
        if (col.CompareTag("Obstacle")) return CollisionType.Obstacle;
        if (col.CompareTag("Building")) return CollisionType.Building;
        if (col.CompareTag("Vehicle")) return CollisionType.Vehicle;

        return CollisionType.None;
    }

    private bool IsSelfCollider(Collider c)
    {
        if (c == null) return false;
        return (c.transform == transform) || c.transform.IsChildOf(transform);
    }

    private bool PredictCollision(Vector3 from, Vector3 to, out CollisionType hitType, out RaycastHit bestHit)
    {
        hitType = CollisionType.None;
        bestHit = default;

        Vector3 dir = to - from;
        dir.y = 0f;
        float dist = dir.magnitude;
        if (dist < 1e-4f) return false;
        dir /= dist;

        float radius = Mathf.Max(0.01f, agentRadius);
        float height = Mathf.Max(radius * 2f, agentHeight);

        Vector3 p1 = from + Vector3.up * (height - radius);
        Vector3 p2 = from + Vector3.up * radius;

        float castDist = dist + collisionCastSkin;

        RaycastHit[] hits = Physics.CapsuleCastAll(
            p1, p2, radius,
            dir, castDist,
            collisionMask,
            QueryTriggerInteraction.Ignore
        );

        if (hits == null || hits.Length == 0) return false;

        bool anyRelevant = false;
        float bestDist = float.PositiveInfinity;

        for (int i = 0; i < hits.Length; i++)
        {
            var h = hits[i];
            Collider col = h.collider;
            if (col == null) continue;
            if (IsSelfCollider(col)) continue;

            var t = TagToCollisionType(col);
            if (t == CollisionType.None) continue;

            anyRelevant = true;
            hitType |= t;

            if (h.distance < bestDist)
            {
                bestDist = h.distance;
                bestHit = h;
            }
        }

        return anyRelevant;
    }

    public float CurrentRemainingTime => _currentRemainingTime;

    [Header("Ground Align (Stair) Settings")]
    public bool alignYOnStair = true;
    public string stairTagName = "stair";

    public LayerMask groundAlignMask = ~0;

    public float groundRayStartHeight = 2.0f;
    public float groundRayMaxDistance = 5.0f;

    public float groundPivotYOffset = 0.0f;

    public float stairYSmoothTime = 0.05f;

    private float _stairYVel = 0f;

    private bool TryAdjustYToStair(ref Vector3 target)
    {
        if (!alignYOnStair) return false;

        Vector3 origin = target + Vector3.up * groundRayStartHeight;

        if (Physics.Raycast(
                origin,
                Vector3.down,
                out RaycastHit hit,
                groundRayStartHeight + groundRayMaxDistance,
                groundAlignMask,
                QueryTriggerInteraction.Ignore))
        {
            if (hit.collider != null && hit.collider.CompareTag(stairTagName))
            {
                float desiredY = hit.point.y + groundPivotYOffset;
                target.y = Mathf.SmoothDamp(transform.position.y, desiredY, ref _stairYVel, stairYSmoothTime);
                return true;
            }
        }

        return false;
    }

    private MotionState GetOrCreateMotionState(Transform t)
    {
        if (t == null) return null;

        if (!_motionStates.TryGetValue(t, out MotionState st))
        {
            st = new MotionState();
            _motionStates[t] = st;
        }

        return st;
    }

    private bool TryGetBootstrapVelocity(Transform t, out Vector3 planarVelocity, out string source)
    {
        planarVelocity = Vector3.zero;
        source = "none";

        if (t == null) return false;

        float minSq = bootstrapVelocityEpsilon * bootstrapVelocityEpsilon;

        if (t == transform && seedSelfVelocityFromRigidbody && rb != null)
        {
            Vector3 rv = rb.velocity;
            rv.y = 0f;

            if (rv.sqrMagnitude > minSq)
            {
                planarVelocity = rv;
                source = "self_rigidbody";
                return true;
            }
        }

        Rigidbody targetRb = t.GetComponent<Rigidbody>();
        if (targetRb != null)
        {
            Vector3 rv = targetRb.velocity;
            rv.y = 0f;

            if (rv.sqrMagnitude > minSq)
            {
                planarVelocity = rv;
                source = "rigidbody";
                return true;
            }
        }

        var go = t.gameObject;
        Component cc = go.GetComponent("CarController");
        if (cc != null)
        {
            try
            {
                var prop = cc.GetType().GetProperty("CurrentSpeed");
                if (prop != null)
                {
                    object v = prop.GetValue(cc, null);
                    if (v is float speed)
                    {
                        Vector3 vel = go.transform.forward * speed;
                        vel.y = 0f;
                        if (vel.sqrMagnitude > minSq)
                        {
                            planarVelocity = vel;
                            source = "carcontroller_property";
                            return true;
                        }
                    }
                }

                var field = cc.GetType().GetField("CurrentSpeed");
                if (field != null)
                {
                    object v = field.GetValue(cc);
                    if (v is float speed)
                    {
                        Vector3 vel = go.transform.forward * speed;
                        vel.y = 0f;
                        if (vel.sqrMagnitude > minSq)
                        {
                            planarVelocity = vel;
                            source = "carcontroller_field";
                            return true;
                        }
                    }
                }
            }
            catch { }
        }

        return false;
    }

    private void PrimeSelfMotionState()
    {
        MotionState st = GetOrCreateMotionState(transform);
        if (st == null) return;

        float now = Time.time;
        Vector3 pos = transform.position;

        if (!st.initialized)
        {
            st.initialized = true;
            st.lastPos = pos;
            st.lastTime = now;
            st.currentVelocity = Vector3.zero;
            st.previousVelocity = Vector3.zero;
            st.lastVelocityUpdateTime = now;
            st.lastDelta = Vector3.zero;
            st.lastSampleDt = 0f;
            st.lastVelocitySource = "init_zero";
        }

        if (TryGetBootstrapVelocity(transform, out Vector3 bootstrapVel, out string source))
        {
            st.currentVelocity = bootstrapVel;
            st.previousVelocity = bootstrapVel;
            st.lastVelocityUpdateTime = now;
            st.lastVelocitySource = source;
        }
    }

    private string GetVelocitySource(Transform t)
    {
        if (t == null) return "null";
        if (_motionStates.TryGetValue(t, out MotionState st) && !string.IsNullOrEmpty(st.lastVelocitySource))
            return st.lastVelocitySource;
        return "unknown";
    }

    private void LogVelocityPayloadDebug(string phase, Transform t, Vector3 currentVel, Vector3 previousVel)
    {
        if (!logVelocityPayloadDetail || t == null) return;

        if (!_motionStates.TryGetValue(t, out MotionState st))
        {
            Debug.Log($"[AnchorClientWM][VelocityDebug][{phase}] no state for {t.name}");
            return;
        }

        _velocityDebugSeq++;

        Debug.Log(
            $"[AnchorClientWM][VelocityDebug][{phase}][{_velocityDebugSeq}] " +
            $"agent={agentIndex}, name={t.name}, " +
            $"pos=({t.position.x:F4}, {t.position.z:F4}), " +
            $"lastPos=({st.lastPos.x:F4}, {st.lastPos.z:F4}), " +
            $"delta=({st.lastDelta.x:F4}, {st.lastDelta.z:F4}), " +
            $"dt={st.lastSampleDt:F5}, " +
            $"current=({currentVel.x:F4}, {currentVel.z:F4}), " +
            $"previous=({previousVel.x:F4}, {previousVel.z:F4}), " +
            $"source={st.lastVelocitySource}, " +
            $"lastVelocityUpdateAgo={(Time.time - st.lastVelocityUpdateTime):F4}"
        );
    }

    private void UpdateMotionState(Transform t)
    {
        if (t == null) return;

        float now = Time.time;
        Vector3 pos = t.position;

        MotionState st = GetOrCreateMotionState(t);
        if (st == null) return;

        if (!st.initialized)
        {
            st.initialized = true;
            st.lastPos = pos;
            st.lastTime = now;
            st.currentVelocity = Vector3.zero;
            st.previousVelocity = Vector3.zero;
            st.lastVelocityUpdateTime = now;
            st.lastDelta = Vector3.zero;
            st.lastSampleDt = 0f;
            st.lastVelocitySource = "init_zero";

            if (TryGetBootstrapVelocity(t, out Vector3 bootstrapVel, out string bootstrapSource))
            {
                st.currentVelocity = bootstrapVel;
                st.previousVelocity = bootstrapVel;
                st.lastVelocityUpdateTime = now;
                st.lastVelocitySource = bootstrapSource;
            }

            if (logVelocityDebug && t == transform)
            {
                Debug.Log(
                    $"[AnchorClientWM][VelocityInit] self current=({st.currentVelocity.x:F4}, {st.currentVelocity.z:F4}) " +
                    $"previous=({st.previousVelocity.x:F4}, {st.previousVelocity.z:F4}) source={st.lastVelocitySource}"
                );
            }

            return;
        }

        float dt = now - st.lastTime;
        if (dt <= 1e-6f) return;

        Vector3 delta = pos - st.lastPos;
        delta.y = 0f;

        st.lastPos = pos;
        st.lastTime = now;
        st.lastDelta = delta;
        st.lastSampleDt = dt;

        float epsSq = motionPositionEpsilon * motionPositionEpsilon;

        if (delta.sqrMagnitude > epsSq)
        {
            st.previousVelocity = st.currentVelocity;
            st.currentVelocity = delta / dt;
            st.currentVelocity.y = 0f;
            st.lastVelocityUpdateTime = now;
            st.lastVelocitySource = "transform_delta";
        }
        else
        {
            if (TryGetBootstrapVelocity(t, out Vector3 knownVel, out string knownSource))
            {
                st.previousVelocity = st.currentVelocity;
                st.currentVelocity = knownVel;
                st.currentVelocity.y = 0f;
                st.lastVelocityUpdateTime = now;
                st.lastVelocitySource = knownSource;
            }
            else if (now - st.lastVelocityUpdateTime > stationaryResetSec)
            {
                if (st.currentVelocity.sqrMagnitude > 0f)
                    st.previousVelocity = st.currentVelocity;

                st.currentVelocity = Vector3.zero;
                st.lastVelocityUpdateTime = now;
                st.lastVelocitySource = "stationary_reset_zero";
            }
        }
    }

    private void RegisterSelfMovementStep(Vector3 prevPos, Vector3 newPos, float dt)
    {
        MotionState st = GetOrCreateMotionState(transform);
        if (st == null) return;

        float safeDt = Mathf.Max(minStepDt, dt);

        Vector3 delta = newPos - prevPos;
        delta.y = 0f;

        float now = Time.time;
        float epsSq = motionPositionEpsilon * motionPositionEpsilon;

        if (!st.initialized)
        {
            st.initialized = true;
            st.lastPos = newPos;
            st.lastTime = now;
            st.currentVelocity = Vector3.zero;
            st.previousVelocity = Vector3.zero;
            st.lastVelocityUpdateTime = now;
            st.lastDelta = Vector3.zero;
            st.lastSampleDt = 0f;
            st.lastVelocitySource = "self_step_init";
        }

        st.previousVelocity = st.currentVelocity;
        st.currentVelocity = (delta.sqrMagnitude > epsSq) ? (delta / safeDt) : Vector3.zero;
        st.currentVelocity.y = 0f;

        st.lastPos = newPos;
        st.lastTime = now;
        st.lastVelocityUpdateTime = now;
        st.lastDelta = delta;
        st.lastSampleDt = safeDt;
        st.lastVelocitySource = (delta.sqrMagnitude > epsSq) ? "self_playback_step" : "self_playback_zero";
    }

    private Vector3 GetTrackedVelocity(Transform t)
    {
        if (t == null) return Vector3.zero;
        if (_motionStates.TryGetValue(t, out MotionState st)) return st.currentVelocity;
        return Vector3.zero;
    }

    private Vector3 GetTrackedPreviousVelocity(Transform t)
    {
        if (t == null) return Vector3.zero;
        if (_motionStates.TryGetValue(t, out MotionState st)) return st.previousVelocity;
        return Vector3.zero;
    }

    private void RefreshNearbyMotionStates()
    {
        float maxAgentDistSq = nearbyAgentRadius * nearbyAgentRadius;
        float maxObjDistSq = nearbyDynamicRadius * nearbyDynamicRadius;
        Vector3 myPos = transform.position;

        GameObject[] agentObjs = null;
        try { agentObjs = GameObject.FindGameObjectsWithTag(agentTag); } catch { }

        if (agentObjs != null)
        {
            for (int i = 0; i < agentObjs.Length; i++)
            {
                if (agentObjs[i] == null) continue;
                Transform t = agentObjs[i].transform;
                if (t == transform) continue;

                Vector3 d = t.position - myPos;
                d.y = 0f;
                if (d.sqrMagnitude <= maxAgentDistSq)
                    UpdateMotionState(t);
            }
        }

        GameObject[] dynObjs = null;
        try { dynObjs = GameObject.FindGameObjectsWithTag(dynamicObjectTag); } catch { }

        if (dynObjs != null)
        {
            for (int i = 0; i < dynObjs.Length; i++)
            {
                if (dynObjs[i] == null) continue;
                Transform t = dynObjs[i].transform;

                Vector3 d = t.position - myPos;
                d.y = 0f;
                if (d.sqrMagnitude <= maxObjDistSq)
                    UpdateMotionState(t);
            }
        }
    }

    private float[] ToPlanarArray(Vector3 v)
    {
        return new float[]
        {
            flipX ? -v.x : v.x,
            flipZ ? -v.z : v.z
        };
    }

    private bool IsSameGroup(Transform other)
    {
        if (other == null) return false;

        for (int i = 0; i < groupMembers.Count; i++)
        {
            if (groupMembers[i] == other) return true;
        }

        return false;
    }

    private Vector3 GetDynamicObjectVelocity(GameObject go)
    {
        if (go == null) return Vector3.zero;

        Rigidbody objRb = go.GetComponent<Rigidbody>();
        if (objRb != null) return objRb.velocity;

        Component cc = go.GetComponent("CarController");
        if (cc != null)
        {
            try
            {
                var prop = cc.GetType().GetProperty("CurrentSpeed");
                if (prop != null)
                {
                    object v = prop.GetValue(cc, null);
                    if (v is float speed) return go.transform.forward * speed;
                }

                var field = cc.GetType().GetField("CurrentSpeed");
                if (field != null)
                {
                    object v = field.GetValue(cc);
                    if (v is float speed) return go.transform.forward * speed;
                }
            }
            catch { }
        }

        return GetTrackedVelocity(go.transform);
    }

    private List<float[]> GetNearbyAgentRows(Vector3 myCurrentVelWorld)
    {
        List<(Transform tr, float distSq)> candidates = new List<(Transform tr, float distSq)>();
        Vector3 myPos = transform.position;
        float maxDistSq = nearbyAgentRadius * nearbyAgentRadius;

        GameObject[] objs = null;
        try { objs = GameObject.FindGameObjectsWithTag(agentTag); } catch { }

        if (objs != null)
        {
            for (int i = 0; i < objs.Length; i++)
            {
                if (objs[i] == null) continue;
                Transform t = objs[i].transform;
                if (t == transform) continue;
                if (!objs[i].activeInHierarchy) continue;

                Vector3 d = t.position - myPos;
                d.y = 0f;
                float distSq = d.sqrMagnitude;
                if (distSq > maxDistSq) continue;

                candidates.Add((t, distSq));
            }
        }

        candidates.Sort((a, b) =>
        {
            bool aSame = IsSameGroup(a.tr);
            bool bSame = IsSameGroup(b.tr);

            if (aSame != bSame)
                return aSame ? -1 : 1;

            return a.distSq.CompareTo(b.distSq);
        });

        List<float[]> result = new List<float[]>(maxNearbyAgents);

        int count = Mathf.Min(maxNearbyAgents, candidates.Count);
        for (int i = 0; i < count; i++)
        {
            Transform other = candidates[i].tr;
            Vector3 otherVel = GetTrackedVelocity(other);

            Vector3 relPos = other.position - transform.position;
            Vector3 relVel = otherVel - myCurrentVelWorld;

            result.Add(new float[]
            {
                flipX ? -relPos.x : relPos.x,
                flipZ ? -relPos.z : relPos.z,
                flipX ? -relVel.x : relVel.x,
                flipZ ? -relVel.z : relVel.z,
                IsSameGroup(other) ? 1f : 0f
            });
        }

        if (zeroPadWMInputs)
        {
            while (result.Count < maxNearbyAgents)
                result.Add(new float[] { 0f, 0f, 0f, 0f, 0f });
        }

        return result;
    }

    private List<float[]> GetNearbyDynamicRows(Vector3 myCurrentVelWorld)
    {
        List<(GameObject go, float distSq)> candidates = new List<(GameObject go, float distSq)>();
        Vector3 myPos = transform.position;
        float maxDistSq = nearbyDynamicRadius * nearbyDynamicRadius;

        GameObject[] objs = null;
        try { objs = GameObject.FindGameObjectsWithTag(dynamicObjectTag); } catch { }

        if (objs != null)
        {
            for (int i = 0; i < objs.Length; i++)
            {
                if (objs[i] == null) continue;
                if (!objs[i].activeInHierarchy) continue;

                Vector3 d = objs[i].transform.position - myPos;
                d.y = 0f;
                float distSq = d.sqrMagnitude;
                if (distSq > maxDistSq) continue;

                candidates.Add((objs[i], distSq));
            }
        }

        candidates.Sort((a, b) => a.distSq.CompareTo(b.distSq));

        List<float[]> result = new List<float[]>(maxNearbyDynamicObjects);

        int count = Mathf.Min(maxNearbyDynamicObjects, candidates.Count);
        for (int i = 0; i < count; i++)
        {
            GameObject go = candidates[i].go;
            Vector3 objVel = GetDynamicObjectVelocity(go);

            Vector3 relPos = go.transform.position - transform.position;
            Vector3 relVel = objVel - myCurrentVelWorld;

            result.Add(new float[]
            {
                flipX ? -relPos.x : relPos.x,
                flipZ ? -relPos.z : relPos.z,
                flipX ? -relVel.x : relVel.x,
                flipZ ? -relVel.z : relVel.z
            });
        }

        if (zeroPadWMInputs)
        {
            while (result.Count < maxNearbyDynamicObjects)
                result.Add(new float[] { 0f, 0f, 0f, 0f });
        }

        return result;
    }
}