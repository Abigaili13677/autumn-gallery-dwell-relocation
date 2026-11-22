# 资料约定

CSV 采用 UTF-8 编码。日期使用年、月、日，数值以十进制表示。字段为空表示来源未提供该项或该项不适用，含义以表约定为准。

匿名家庭号可在同一 visit 内关联成人和儿童，跨 visit 不做永久身份归并。定位分钟从当地开馆时点起算，定位记录为采样点，无信号并非离馆。connections 为有向连接；access=step_only 时不能给需无障碍通行的访客使用。spotchecks 是只覆盖当时位置和时间窗的独立人工观察，reason 由人工登记。
calendar 给出不同平面版本、开闭和活动场次。baseline 日包括旧区，trial 日有临时试行区。评价保留原有效体验指馆方 services 中列出的首选及可接受替代；容量以同一时窗内在场家庭数计，排队外溢可占相邻区域的承载。路线复核按 mobility/type 保底，保底参数使用 rules。未覆盖时段保留观察不足。

## 文件来源

- `connections.csv`。布局版本中的有向动线及无障碍条件。 记录键为 `layout`、`origin`、`dest`。
- `services.csv`。展项、可接受的体验替代和同窗承载。capacity 为家庭数。 记录键为 `exhibit`。
- `calendar.csv`。场馆开放、作业平面及讲解登记。 记录键为 `day`、`exhibit`、`from_minute`。
- `visits.csv`。家庭访问的在场人数与日期分区证据。 记录键为 `visit`。
- `positions.csv`。各家庭成员的匿名采样点。 记录键为 `ping`。
- `spotchecks.csv`。独立人工停留与排队抽记，未认定的空档没有观察行。 记录键为 `observation`。
- `plans.csv`。改造选项与已试行范围。 记录键为 `plan`。
- `rules.csv`。相同观察条件下保留体验、队列上限和复核窗口。 记录键为 `scope`。
