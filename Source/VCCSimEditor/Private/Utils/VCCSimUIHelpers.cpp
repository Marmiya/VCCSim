/*
* Copyright (C) 2025 Visual Computing Research Center, Shenzhen University
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU Affero General Public License as published
* by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#include "Utils/VCCSimUIHelpers.h"
#include "Brushes/SlateColorBrush.h"
#include "Brushes/SlateRoundedBoxBrush.h"
#include "Framework/Notifications/NotificationManager.h"
#include "Styling/AppStyle.h"
#include "Styling/CoreStyle.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Notifications/SNotificationList.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"

namespace
{
    FLinearColor SRGB(uint8 R, uint8 G, uint8 B, float Alpha = 1.0f)
    {
        FLinearColor C = FLinearColor::FromSRGBColor(FColor(R, G, B, 255));
        C.A = Alpha;
        return C;
    }

    FButtonStyle MakeRoundedButtonStyle(
        const FLinearColor& NormalBg, const FLinearColor& NormalBorder,
        const FLinearColor& HoverBg,  const FLinearColor& HoverBorder,
        const FLinearColor& PressBg,  const FLinearColor& PressBorder,
        const FLinearColor& TextColor,
        float Radius = 5.0f,
        float BorderWidth = 1.0f)
    {
        FButtonStyle Style = FAppStyle::Get().GetWidgetStyle<FButtonStyle>("FlatButton.Default");
        Style.SetNormal(FSlateRoundedBoxBrush(NormalBg, Radius, NormalBorder, BorderWidth));
        Style.SetHovered(FSlateRoundedBoxBrush(HoverBg, Radius, HoverBorder, BorderWidth));
        Style.SetPressed(FSlateRoundedBoxBrush(PressBg, Radius, PressBorder, BorderWidth));
        Style.SetDisabled(FSlateRoundedBoxBrush(
            SRGB(24, 28, 36, 0.7f), Radius, SRGB(38, 44, 56, 0.7f), BorderWidth));
        Style.SetNormalPadding(FMargin(0.f));
        Style.SetPressedPadding(FMargin(0.f, 1.f, 0.f, 0.f));
        Style.SetNormalForeground(TextColor);
        Style.SetHoveredForeground(TextColor);
        Style.SetPressedForeground(TextColor);
        Style.SetDisabledForeground(FVCCSimUIHelpers::ColorTextMuted());
        return Style;
    }
}

// ============================================================================
// DESIGN TOKENS — COLORS & TYPOGRAPHY
// ============================================================================

FLinearColor FVCCSimUIHelpers::ColorCanvas()        { return SRGB(17, 19, 24); }
FLinearColor FVCCSimUIHelpers::ColorHeader()        { return SRGB(22, 26, 34); }
FLinearColor FVCCSimUIHelpers::ColorCard()          { return SRGB(25, 29, 36); }
FLinearColor FVCCSimUIHelpers::ColorWell()          { return SRGB(16, 19, 25); }
FLinearColor FVCCSimUIHelpers::ColorBorder()        { return SRGB(40, 47, 58); }
FLinearColor FVCCSimUIHelpers::ColorDivider()       { return SRGB(36, 42, 53); }

FLinearColor FVCCSimUIHelpers::ColorAccent()        { return SRGB(46, 168, 245); }
FLinearColor FVCCSimUIHelpers::ColorSuccess()       { return SRGB(36, 184, 118); }
FLinearColor FVCCSimUIHelpers::ColorDanger()        { return SRGB(218, 76, 88); }
FLinearColor FVCCSimUIHelpers::ColorAmber()         { return SRGB(235, 174, 66); }

FLinearColor FVCCSimUIHelpers::ColorTextPrimary()   { return SRGB(236, 240, 246); }
FLinearColor FVCCSimUIHelpers::ColorTextSecondary() { return SRGB(154, 166, 182); }
FLinearColor FVCCSimUIHelpers::ColorTextMuted()     { return SRGB(98, 109, 125); }

FSlateFontInfo FVCCSimUIHelpers::FontTitle()        { return FCoreStyle::GetDefaultFontStyle("Bold", 11); }
FSlateFontInfo FVCCSimUIHelpers::FontCardTitle()    { return FCoreStyle::GetDefaultFontStyle("Bold", 9); }
FSlateFontInfo FVCCSimUIHelpers::FontSubHeader()    { return FCoreStyle::GetDefaultFontStyle("Bold", 8); }
FSlateFontInfo FVCCSimUIHelpers::FontLabel()        { return FCoreStyle::GetDefaultFontStyle("Regular", 8.5f); }
FSlateFontInfo FVCCSimUIHelpers::FontMicroLabel()   { return FCoreStyle::GetDefaultFontStyle("Regular", 7.8f); }
FSlateFontInfo FVCCSimUIHelpers::FontButton()       { return FCoreStyle::GetDefaultFontStyle("Bold", 8.5f); }
FSlateFontInfo FVCCSimUIHelpers::FontMono()         { return FCoreStyle::GetDefaultFontStyle("Mono", 8.2f); }

// ============================================================================
// DESIGN TOKENS — BRUSHES & BUTTON STYLES
// ============================================================================

const FSlateBrush* FVCCSimUIHelpers::GetCanvasBrush()
{
    static const FSlateColorBrush Brush(ColorCanvas());
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetHeaderBrush()
{
    static const FSlateColorBrush Brush(ColorHeader());
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetCardBrush()
{
    static const FSlateRoundedBoxBrush Brush(ColorCard(), 8.0f, ColorBorder(), 1.0f);
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetWellBrush()
{
    static const FSlateRoundedBoxBrush Brush(ColorWell(), 5.0f, SRGB(34, 40, 50), 1.0f);
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetDividerBrush()
{
    static const FSlateColorBrush Brush(ColorDivider());
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetSegmentedTrackBrush()
{
    static const FSlateRoundedBoxBrush Brush(SRGB(14, 16, 22), 7.0f, SRGB(36, 42, 54), 1.0f);
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetPillNeutralBrush()
{
    static const FSlateRoundedBoxBrush Brush(SRGB(30, 35, 45), 5.0f, SRGB(48, 56, 70), 1.0f);
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetPillAccentBrush()
{
    static const FSlateRoundedBoxBrush Brush(SRGB(46, 168, 245, 0.18f), 5.0f, SRGB(46, 168, 245, 0.85f), 1.0f);
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetPillSuccessBrush()
{
    static const FSlateRoundedBoxBrush Brush(SRGB(36, 184, 118, 0.18f), 5.0f, SRGB(36, 184, 118, 0.85f), 1.0f);
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetPillAmberBrush()
{
    static const FSlateRoundedBoxBrush Brush(SRGB(235, 174, 66, 0.16f), 5.0f, SRGB(235, 174, 66, 0.75f), 1.0f);
    return &Brush;
}

const FSlateBrush* FVCCSimUIHelpers::GetPillDisabledBrush()
{
    static const FSlateRoundedBoxBrush Brush(SRGB(21, 24, 31, 0.7f), 5.0f, SRGB(33, 38, 48, 0.7f), 1.0f);
    return &Brush;
}

const FButtonStyle& FVCCSimUIHelpers::GetSecondaryButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(35, 41, 52),  SRGB(52, 61, 77),
        SRGB(45, 53, 68),  SRGB(70, 82, 102),
        SRGB(28, 33, 43),  SRGB(44, 52, 66),
        ColorTextPrimary());
    return Style;
}

const FButtonStyle& FVCCSimUIHelpers::GetPrimaryButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(30, 128, 206), SRGB(56, 156, 232),
        SRGB(42, 146, 228), SRGB(82, 176, 246),
        SRGB(24, 108, 178), SRGB(44, 134, 206),
        SRGB(255, 255, 255));
    return Style;
}

const FButtonStyle& FVCCSimUIHelpers::GetSuccessButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(28, 150, 96),  SRGB(44, 178, 118),
        SRGB(36, 172, 112), SRGB(62, 198, 136),
        SRGB(22, 128, 82),  SRGB(36, 154, 100),
        SRGB(255, 255, 255));
    return Style;
}

const FButtonStyle& FVCCSimUIHelpers::GetDangerButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(186, 58, 69),  SRGB(214, 78, 90),
        SRGB(208, 70, 82),  SRGB(234, 96, 108),
        SRGB(156, 46, 56),  SRGB(184, 64, 74),
        SRGB(255, 255, 255));
    return Style;
}

const FButtonStyle& FVCCSimUIHelpers::GetGhostButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(0, 0, 0, 0.0f),   SRGB(0, 0, 0, 0.0f),
        SRGB(44, 52, 66, 0.9f), SRGB(58, 68, 86, 0.9f),
        SRGB(32, 38, 49, 0.9f), SRGB(46, 54, 70, 0.9f),
        ColorTextSecondary(), 4.0f, 1.0f);
    return Style;
}

const FButtonStyle& FVCCSimUIHelpers::GetChipButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(0, 0, 0, 0.0f),    SRGB(0, 0, 0, 0.0f),
        SRGB(255, 255, 255, 0.06f), SRGB(0, 0, 0, 0.0f),
        SRGB(255, 255, 255, 0.02f), SRGB(0, 0, 0, 0.0f),
        ColorTextPrimary(), 5.0f, 0.0f);
    return Style;
}

const FButtonStyle& FVCCSimUIHelpers::GetTabActiveButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(36, 44, 58),  SRGB(46, 168, 245, 0.75f),
        SRGB(42, 52, 68),  SRGB(46, 168, 245, 0.95f),
        SRGB(32, 39, 52),  SRGB(46, 168, 245, 0.85f),
        ColorTextPrimary(), 5.0f, 1.0f);
    return Style;
}

const FButtonStyle& FVCCSimUIHelpers::GetTabInactiveButtonStyle()
{
    static const FButtonStyle Style = MakeRoundedButtonStyle(
        SRGB(0, 0, 0, 0.0f),    SRGB(0, 0, 0, 0.0f),
        SRGB(28, 33, 44, 0.85f), SRGB(0, 0, 0, 0.0f),
        SRGB(22, 26, 35, 0.85f), SRGB(0, 0, 0, 0.0f),
        ColorTextSecondary(), 5.0f, 0.0f);
    return Style;
}

// ============================================================================
// LAYOUT & CONTAINER PRIMITIVES
// ============================================================================

TSharedRef<SWidget> FVCCSimUIHelpers::CreateSeparator()
{
    return SNew(SBox)
        .HeightOverride(1.0f)
        [
            SNew(SBorder)
            .BorderImage(GetDividerBrush())
            .Padding(0)
        ];
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateSectionHeader(const FString& Title)
{
    return SNew(STextBlock)
        .Text(FText::FromString(Title))
        .Font(FontSubHeader())
        .ColorAndOpacity(ColorTextSecondary())
        .TransformPolicy(ETextTransformPolicy::ToUpper);
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateWell(TSharedRef<SWidget> Content, const FMargin& Padding)
{
    return SNew(SBorder)
        .BorderImage(GetWellBrush())
        .Padding(Padding)
        [
            Content
        ];
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateCard(
    const FString& Title,
    TSharedRef<SWidget> Content,
    TSharedPtr<SWidget> HeaderRight)
{
    TSharedRef<SHorizontalBox> HeaderRow = SNew(SHorizontalBox)
        + SHorizontalBox::Slot()
        .FillWidth(1.f)
        .VAlign(VAlign_Center)
        [
            SNew(STextBlock)
            .Text(FText::FromString(Title))
            .Font(FontCardTitle())
            .ColorAndOpacity(ColorTextPrimary())
        ];

    if (HeaderRight.IsValid())
    {
        HeaderRow->AddSlot()
            .AutoWidth()
            .VAlign(VAlign_Center)
            .Padding(FMargin(8.f, 0.f, 0.f, 0.f))
            [
                HeaderRight.ToSharedRef()
            ];
    }

    return SNew(SBorder)
        .BorderImage(GetCardBrush())
        .Padding(FMargin(10.f, 9.f))
        [
            SNew(SVerticalBox)
            + SVerticalBox::Slot()
            .AutoHeight()
            .Padding(FMargin(0.f, 0.f, 0.f, 7.f))
            [
                HeaderRow
            ]
            + SVerticalBox::Slot()
            .AutoHeight()
            .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
            [
                CreateSeparator()
            ]
            + SVerticalBox::Slot()
            .AutoHeight()
            [
                Content
            ]
        ];
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateCollapsibleCard(
    const FString& Title,
    TSharedRef<SWidget> Content,
    bool& bExpanded,
    TSharedPtr<SWidget> HeaderRight)
{
    TSharedRef<SHorizontalBox> HeaderRow = SNew(SHorizontalBox)
        + SHorizontalBox::Slot()
        .AutoWidth()
        .VAlign(VAlign_Center)
        .Padding(FMargin(0.f, 0.f, 6.f, 0.f))
        [
            SNew(STextBlock)
            .Text_Lambda([&bExpanded]()
            {
                return FText::FromString(bExpanded ? TEXT("▾") : TEXT("▸"));
            })
            .Font(FontCardTitle())
            .ColorAndOpacity(ColorAccent())
        ]
        + SHorizontalBox::Slot()
        .FillWidth(1.f)
        .VAlign(VAlign_Center)
        [
            SNew(STextBlock)
            .Text(FText::FromString(Title))
            .Font(FontCardTitle())
            .ColorAndOpacity(ColorTextPrimary())
        ];

    if (HeaderRight.IsValid())
    {
        HeaderRow->AddSlot()
            .AutoWidth()
            .VAlign(VAlign_Center)
            .Padding(FMargin(8.f, 0.f, 0.f, 0.f))
            [
                HeaderRight.ToSharedRef()
            ];
    }

    return SNew(SBorder)
        .BorderImage(GetCardBrush())
        .Padding(FMargin(10.f, 7.f))
        [
            SNew(SVerticalBox)
            + SVerticalBox::Slot()
            .AutoHeight()
            [
                SNew(SButton)
                .ButtonStyle(&GetChipButtonStyle())
                .ContentPadding(FMargin(0.f, 2.f))
                .OnClicked_Lambda([&bExpanded]() -> FReply
                {
                    bExpanded = !bExpanded;
                    return FReply::Handled();
                })
                [
                    HeaderRow
                ]
            ]
            + SVerticalBox::Slot()
            .AutoHeight()
            [
                SNew(SVerticalBox)
                .Visibility_Lambda([&bExpanded]()
                {
                    return bExpanded ? EVisibility::Visible : EVisibility::Collapsed;
                })
                + SVerticalBox::Slot()
                .AutoHeight()
                .Padding(FMargin(0.f, 6.f, 0.f, 8.f))
                [
                    CreateSeparator()
                ]
                + SVerticalBox::Slot()
                .AutoHeight()
                [
                    Content
                ]
            ]
        ];
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateStatusBadge(
    TFunction<FText()> TextFn,
    TFunction<FLinearColor()> AccentColorFn)
{
    return SNew(SBorder)
        .BorderImage(GetWellBrush())
        .Padding(FMargin(7.f, 2.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot()
            .AutoWidth()
            .VAlign(VAlign_Center)
            .Padding(FMargin(0.f, 0.f, 5.f, 0.f))
            [
                SNew(STextBlock)
                .Text(FText::FromString(TEXT("●")))
                .Font(FCoreStyle::GetDefaultFontStyle("Bold", 7))
                .ColorAndOpacity_Lambda([AccentColorFn]()
                {
                    return AccentColorFn ? FSlateColor(AccentColorFn()) : FSlateColor(ColorTextMuted());
                })
            ]
            + SHorizontalBox::Slot()
            .AutoWidth()
            .VAlign(VAlign_Center)
            [
                SNew(STextBlock)
                .Text_Lambda([TextFn]() { return TextFn ? TextFn() : FText::GetEmpty(); })
                .Font(FontMicroLabel())
                .ColorAndOpacity(ColorTextSecondary())
            ]
        ];
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreatePropertyRow(
    const FString& Label,
    TSharedRef<SWidget> Content,
    float MinLabelWidth)
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot()
        .AutoWidth()
        .VAlign(VAlign_Center)
        .Padding(FMargin(0.f, 0.f, 8.f, 0.f))
        [
            SNew(STextBlock)
            .Text(FText::FromString(Label))
            .MinDesiredWidth(MinLabelWidth)
            .Font(FontLabel())
            .ColorAndOpacity(ColorTextSecondary())
        ]
        + SHorizontalBox::Slot()
        .FillWidth(1.0f)
        .VAlign(VAlign_Center)
        [
            Content
        ];
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateLabeledField(
    const FString& Label,
    TSharedRef<SWidget> Content,
    const FString& ToolTip,
    TFunction<bool()> IsEnabledFn)
{
    TSharedRef<STextBlock> LabelWidget = SNew(STextBlock)
        .Text(FText::FromString(Label))
        .Font(FontMicroLabel())
        .ColorAndOpacity_Lambda([IsEnabledFn]()
        {
            const bool bEnabled = !IsEnabledFn || IsEnabledFn();
            return FSlateColor(bEnabled ? ColorTextSecondary() : ColorTextMuted());
        });

    if (!ToolTip.IsEmpty())
    {
        LabelWidget->SetToolTipText(FText::FromString(ToolTip));
    }

    return SNew(SVerticalBox)
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(1.f, 0.f, 0.f, 2.f))
        [
            LabelWidget
        ]
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            Content
        ];
}

// ============================================================================
// INPUT & ACTION WIDGETS
// ============================================================================

TSharedRef<SWidget> FVCCSimUIHelpers::CreateNumericFieldFloat(
    const FString& Label,
    TSharedPtr<SNumericEntryBox<float>>& SpinBox,
    TOptional<float>& Value,
    float& ActualVariable,
    float MinValue,
    float MaxValue,
    float DeltaValue,
    bool bAllowSpin,
    const FString& ToolTip,
    TFunction<void(float)> OnCommitOrChange,
    TFunction<bool()> IsEnabledFn)
{
    TSharedRef<SNumericEntryBox<float>> Box = SAssignNew(SpinBox, SNumericEntryBox<float>)
        .MinDesiredValueWidth(40.f)
        .Font(FontLabel())
        .Value_Lambda([&Value]() { return Value; })
        .MinValue(MinValue)
        .MaxValue(MaxValue)
        .Delta(DeltaValue)
        .AllowSpin(bAllowSpin)
        .IsEnabled_Lambda([IsEnabledFn]() { return !IsEnabledFn || IsEnabledFn(); })
        .OnValueChanged_Lambda([&Value, &ActualVariable, MinValue, MaxValue, OnCommitOrChange](float NewValue)
        {
            const float Clamped = FMath::Clamp(NewValue, MinValue, MaxValue);
            Value = Clamped;
            ActualVariable = Clamped;
            if (OnCommitOrChange) OnCommitOrChange(Clamped);
        })
        .OnValueCommitted_Lambda([&Value, &ActualVariable, MinValue, MaxValue, OnCommitOrChange](float NewValue, ETextCommit::Type)
        {
            const float Clamped = FMath::Clamp(NewValue, MinValue, MaxValue);
            Value = Clamped;
            ActualVariable = Clamped;
            if (OnCommitOrChange) OnCommitOrChange(Clamped);
        });

    if (!ToolTip.IsEmpty())
    {
        Box->SetToolTipText(FText::FromString(ToolTip));
    }

    return CreateLabeledField(Label, CreateWell(Box, FMargin(3.f, 1.f)), ToolTip, IsEnabledFn);
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateNumericFieldInt(
    const FString& Label,
    TSharedPtr<SNumericEntryBox<int32>>& SpinBox,
    TOptional<int32>& Value,
    int32& ActualVariable,
    int32 MinValue,
    int32 MaxValue,
    int32 DeltaValue,
    bool bAllowSpin,
    const FString& ToolTip,
    TFunction<void(int32)> OnCommitOrChange,
    TFunction<bool()> IsEnabledFn)
{
    TSharedRef<SNumericEntryBox<int32>> Box = SAssignNew(SpinBox, SNumericEntryBox<int32>)
        .MinDesiredValueWidth(36.f)
        .Font(FontLabel())
        .Value_Lambda([&Value]() { return Value; })
        .MinValue(MinValue)
        .MaxValue(MaxValue)
        .Delta(DeltaValue)
        .AllowSpin(bAllowSpin)
        .IsEnabled_Lambda([IsEnabledFn]() { return !IsEnabledFn || IsEnabledFn(); })
        .OnValueChanged_Lambda([&Value, &ActualVariable, MinValue, MaxValue, OnCommitOrChange](int32 NewValue)
        {
            const int32 Clamped = FMath::Clamp(NewValue, MinValue, MaxValue);
            Value = Clamped;
            ActualVariable = Clamped;
            if (OnCommitOrChange) OnCommitOrChange(Clamped);
        })
        .OnValueCommitted_Lambda([&Value, &ActualVariable, MinValue, MaxValue, OnCommitOrChange](int32 NewValue, ETextCommit::Type)
        {
            const int32 Clamped = FMath::Clamp(NewValue, MinValue, MaxValue);
            Value = Clamped;
            ActualVariable = Clamped;
            if (OnCommitOrChange) OnCommitOrChange(Clamped);
        });

    if (!ToolTip.IsEmpty())
    {
        Box->SetToolTipText(FText::FromString(ToolTip));
    }

    return CreateLabeledField(Label, CreateWell(Box, FMargin(3.f, 1.f)), ToolTip, IsEnabledFn);
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateToggleChip(
    const FString& Label,
    const FString& ToolTip,
    TFunction<bool()> IsCheckedFn,
    TFunction<void()> OnToggleFn,
    TFunction<bool()> IsEnabledFn,
    TFunction<bool()> IsAvailableFn,
    bool bUseSuccessAccent)
{
    TSharedRef<SButton> Btn = SNew(SButton)
        .ButtonStyle(&GetChipButtonStyle())
        .ContentPadding(FMargin(0.f))
        .IsEnabled_Lambda([IsEnabledFn, IsAvailableFn]()
        {
            const bool bAvail = !IsAvailableFn || IsAvailableFn();
            const bool bEnab  = !IsEnabledFn || IsEnabledFn();
            return bAvail && bEnab;
        })
        .OnClicked_Lambda([OnToggleFn]() -> FReply
        {
            if (OnToggleFn) OnToggleFn();
            return FReply::Handled();
        })
        [
            SNew(SBorder)
            .BorderImage_Lambda([IsCheckedFn, IsEnabledFn, IsAvailableFn, bUseSuccessAccent]() -> const FSlateBrush*
            {
                const bool bAvail = !IsAvailableFn || IsAvailableFn();
                const bool bEnab  = !IsEnabledFn || IsEnabledFn();
                if (!bAvail || !bEnab)
                {
                    return GetPillDisabledBrush();
                }
                if (IsCheckedFn && IsCheckedFn())
                {
                    return bUseSuccessAccent ? GetPillSuccessBrush() : GetPillAccentBrush();
                }
                return GetPillNeutralBrush();
            })
            .Padding(FMargin(8.f, 4.f))
            [
                SNew(SHorizontalBox)
                + SHorizontalBox::Slot()
                .AutoWidth()
                .VAlign(VAlign_Center)
                .Padding(FMargin(0.f, 0.f, 5.f, 0.f))
                [
                    SNew(STextBlock)
                    .Text_Lambda([IsCheckedFn, IsAvailableFn]()
                    {
                        const bool bAvail = !IsAvailableFn || IsAvailableFn();
                        const bool bOn = bAvail && IsCheckedFn && IsCheckedFn();
                        return FText::FromString(bOn ? TEXT("●") : TEXT("○"));
                    })
                    .Font(FCoreStyle::GetDefaultFontStyle("Bold", 7))
                    .ColorAndOpacity_Lambda([IsCheckedFn, IsEnabledFn, IsAvailableFn, bUseSuccessAccent]()
                    {
                        const bool bAvail = !IsAvailableFn || IsAvailableFn();
                        const bool bEnab  = !IsEnabledFn || IsEnabledFn();
                        if (!bAvail || !bEnab) return FSlateColor(ColorTextMuted());
                        if (IsCheckedFn && IsCheckedFn())
                        {
                            return FSlateColor(bUseSuccessAccent ? ColorSuccess() : ColorAccent());
                        }
                        return FSlateColor(ColorTextMuted());
                    })
                ]
                + SHorizontalBox::Slot()
                .AutoWidth()
                .VAlign(VAlign_Center)
                [
                    SNew(STextBlock)
                    .Text(FText::FromString(Label))
                    .Font(FontLabel())
                    .ColorAndOpacity_Lambda([IsCheckedFn, IsEnabledFn, IsAvailableFn]()
                    {
                        const bool bAvail = !IsAvailableFn || IsAvailableFn();
                        const bool bEnab  = !IsEnabledFn || IsEnabledFn();
                        if (!bAvail || !bEnab) return FSlateColor(ColorTextMuted());
                        return FSlateColor((IsCheckedFn && IsCheckedFn()) ? ColorTextPrimary() : ColorTextSecondary());
                    })
                ]
            ]
        ];

    if (!ToolTip.IsEmpty())
    {
        Btn->SetToolTipText(FText::FromString(ToolTip));
    }

    return Btn;
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateActionButton(
    const FString& Label,
    const FButtonStyle& Style,
    TFunction<FReply()> OnClicked,
    TFunction<bool()> IsEnabledFn,
    const FString& ToolTip,
    const FMargin& Padding)
{
    return CreateDynamicButton(
        [Label]() { return FText::FromString(Label); },
        Style,
        MoveTemp(OnClicked),
        MoveTemp(IsEnabledFn),
        ToolTip,
        Padding,
        nullptr);
}

TSharedRef<SWidget> FVCCSimUIHelpers::CreateDynamicButton(
    TFunction<FText()> TextFn,
    const FButtonStyle& Style,
    TFunction<FReply()> OnClicked,
    TFunction<bool()> IsEnabledFn,
    const FString& ToolTip,
    const FMargin& Padding,
    TSharedPtr<SButton>* OutButton)
{
    TSharedPtr<SButton> BtnPtr;
    SAssignNew(BtnPtr, SButton)
        .ButtonStyle(&Style)
        .ContentPadding(Padding)
        .HAlign(HAlign_Center)
        .VAlign(VAlign_Center)
        .IsEnabled_Lambda([IsEnabledFn]() { return !IsEnabledFn || IsEnabledFn(); })
        .OnClicked_Lambda([OnClicked]() { return OnClicked ? OnClicked() : FReply::Handled(); })
        [
            SNew(STextBlock)
            .Text_Lambda([TextFn]() { return TextFn ? TextFn() : FText::GetEmpty(); })
            .Font(FontButton())
            .Justification(ETextJustify::Center)
        ];

    if (!ToolTip.IsEmpty())
    {
        BtnPtr->SetToolTipText(FText::FromString(ToolTip));
    }
    if (OutButton)
    {
        *OutButton = BtnPtr;
    }
    return BtnPtr.ToSharedRef();
}

// ============================================================================
// NOTIFICATIONS
// ============================================================================

void FVCCSimUIHelpers::ShowNotification(const FString& Message, bool bIsError)
{
    FNotificationInfo NotificationInfo(FText::FromString(Message));
    NotificationInfo.bFireAndForget = true;
    NotificationInfo.FadeOutDuration = 3.0f;
    NotificationInfo.ExpireDuration = 5.0f;

    NotificationInfo.Image = bIsError
        ? FCoreStyle::Get().GetBrush(TEXT("MessageLog.Error"))
        : FAppStyle::GetBrush(TEXT("Icons.Info"));

    FSlateNotificationManager::Get().AddNotification(NotificationInfo);
}
