#ifndef Q1_MODEL_H
#define Q1_MODEL_H

/*
 * model.h —— Q1-NPU 通用推理包（.so 插件 / 静态链接包）统一入口契约。
 *
 * 设计原则：
 * 1. 保持极薄、与具体任务无关：仅承载 ABI 版本、任务类型、硬件版本要求与任务虚表指针；
 * 2. 具体任务接口按领域拆分为独立头文件（如 model/llm.h、model/img2img.h 等）；
 * 3. 每个推理包导出唯一入口符号 q1_model_pkg_get()：
 *    - Linux/Host 上通过 dlopen + dlsym("q1_model_pkg_get") 动态加载；
 *    - 嵌入式裸机上直接静态链接并调用 q1_model_pkg_get()，推理包代码零修改。
 */

#include "../driver/q1-driver.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q1_MODEL_ABI_VERSION 1u
#define Q1_MODEL_PKG_SYMBOL  "q1_model_pkg_get"

typedef enum {
    Q1_TASK_UNKNOWN = 0,
    Q1_TASK_LLM     = 1, /* ops 指向 const Q1_LlmOps*（定义于 model/llm.h） */
    Q1_TASK_IMG2IMG = 2  /* ops 指向 const Q1_Img2ImgOps*（定义于 model/img2img.h） */
} Q1_TaskKind;

typedef struct {
    uint32_t    abi_version;    /* 须等于 Q1_MODEL_ABI_VERSION */
    Q1_TaskKind task_kind;      /* 决定 ops 指向的任务虚表类型 */
    const char* pkg_name;       /* 推理包名称，如 "qwen3_generic" / "qwen3_q1v3" */
    const char* model_family;   /* 适用模型家族，如 "qwen3" */
    uint32_t    required_hw_id; /* Q1_HW_ID_ANY(0) 表示任意硬件/软件，否则须匹配 driver.hw_id */
    const void* ops;            /* 对应 task_kind 的只读操作虚表 */
} Q1_ModelPkg;

typedef const Q1_ModelPkg* (*Q1_ModelPkgGetFn)(void);

/* 推理包唯一导出入口（静态链接或 dlsym 获取）。 */
const Q1_ModelPkg* q1_model_pkg_get(void);

#ifdef __cplusplus
}
#endif

#endif /* Q1_MODEL_H */
